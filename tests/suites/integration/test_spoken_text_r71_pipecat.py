# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any, cast

import pytest

from tests.suites.integration import test_spoken_text_pipecat as f
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from therapy.voice import push


class Landings:
    def __init__(self) -> None:
        self.rows: list[push.Landing] = []
        self.sends: list[str] = []
        self.ledger = push.PushLedger(lambda sid: self.sends.append(sid) or 1)

    def landed(self, landing: push.Landing) -> None:
        self.rows.append(landing)
        self.ledger.land(landing, push.NOBODY)

    def departing(self, slot: str, *, quiet: bool) -> None:
        self.ledger.departing(slot, quiet=quiet)

    def departed(self, slot: str) -> None:
        self.ledger.departed(slot)

    def shown(self, landing_id: str) -> None:
        self.ledger.shown(landing_id)

    async def settled(self, slot: str) -> None:
        await self.ledger.settled(slot)


@pytest.mark.parametrize(
    "reply",
    [
        "🎉\u200d",
        "🏽\ufe0f",
        "\u200d",
        "\U0001fffd",
        "First sentence. 🎉! Last sentence.",
    ],
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_reviewer_lifecycle_inputs_land_and_push(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    reply: str,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(
        f.pipeline, "SmallWebRTCTransport", f.scenario._RecordingTransport
    )
    f.scenario._simulate_stt_on_release(monkeypatch, "Please answer my question.")
    synthesis = f._install_production_voice(monkeypatch)
    histories: list[Any] = []
    aggregated = asyncio.Event()
    aggregator = f.pipeline._CanonicalReplyAwareAssistantAggregator
    original_aggregate = aggregator.push_aggregation

    async def aggregate(self: Any) -> str:
        result = await original_aggregate(self)
        aggregated.set()
        return result

    monkeypatch.setattr(aggregator, "push_aggregation", aggregate)

    class Reply(f.pipeline.DeterministicTestLLM):
        async def process_frame(
            self, frame: f.Frame, direction: f.FrameDirection
        ) -> None:
            if not isinstance(frame, f.LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await f.FrameProcessor.process_frame(self, frame, direction)
            histories.append(list(frame.context.get_messages()))
            await self.push_frame(f.LLMFullResponseStartFrame())
            await self.push_frame(
                f.LLMTextFrame(text=reply if len(histories) == 1 else "Next answer.")
            )
            await self.push_frame(f.LLMFullResponseEndFrame())

    monkeypatch.setattr(f.pipeline, "make_llm_service", Reply)
    store = f.MemoryStore()
    session_id = store.create_session()
    turn_id = uuid.uuid4().hex
    sink = Landings()

    async def deliver(handler: Any, transport: object) -> None:
        await f.scenario._deliver_audio_turn(handler, transport, turn_id)
        await f.scenario._until(lambda: len(sink.rows) == 1, "silent reply landed", 5)
        await asyncio.wait_for(aggregated.wait(), 5)
        await handler(transport, {"type": "user_text", "text": "Please continue."}, "c")
        await f.scenario._until(lambda: len(sink.rows) == 2, "next reply landed", 5)

    with f.finalizing_runner(5) as runner:
        f.scenario._run_bot_with_delivery(
            monkeypatch,
            deliver,
            new_session=False,
            resume_session_id=session_id,
            resume_session_resolved=True,
            landings=sink,
            runner=runner,
        )

    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.status == "completed"
    rows = [
        row
        for row in store.session_turns(session_id)
        if row["id"] == intake.assistant_turn_id
    ]
    assert str(rows[0]["text"]).encode() == reply.encode()
    middle = reply.startswith("First sentence.")
    assert rows[0]["modality"] == ("voice" if middle else "text")
    assert intake.synthesis_attempts == (1 if middle else 0)
    assert len(sink.rows) == len(sink.sends) == 2
    assert sink.rows[0].assistant_turn_ids == (intake.assistant_turn_id,)
    assert sink.rows[0].turn_ids == (turn_id,)
    exported = [
        row
        for session in cast(list[dict[str, Any]], store.export_all()["sessions"])
        for row in session["turns"]
        if row["id"] == intake.assistant_turn_id
    ]
    assert exported[0]["text"].encode() == reply.encode()
    expected = (
        ["First sentence.", "Last sentence.", "Next answer."]
        if middle
        else ["Next answer."]
    )
    assert [request["text"].strip() for request in synthesis.requests] == expected
    assert any(
        message.get("role") == "assistant" and message.get("content") == reply
        for message in histories[1]
    )
    assert store.claim_pending_voice_replies(session_id, claimant="probe") == []


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_joiner_missed_by_the_filter_still_cannot_owe_audio(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    original_filter = f.pipeline.spoken_text

    def missed_control(text: str) -> str:
        return "\u200d" if text.strip() == "🎉\u200d" else original_filter(text)

    monkeypatch.setattr(f.pipeline, "spoken_text", missed_control)
    test_reviewer_lifecycle_inputs_land_and_push(monkeypatch, data_dir, "🎉\u200d")
