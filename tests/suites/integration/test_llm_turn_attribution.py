"""Host-drivable assembler contracts; no transport or model is constructed."""

import asyncio

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from therapy.integrations.pipecat.pipeline import (
    PersistedVoiceTurn,
    UserTurnAssembler,
    UserTurnBuffer,
)


@pytest.mark.parametrize("turn_count", [0, 1, 2])
def test_each_context_carries_only_the_turn_ids_drained_at_its_boundary(
    monkeypatch: pytest.MonkeyPatch, turn_count: int
) -> None:
    turn_ids = (
        "37a669fe-75ef-4983-8f96-304a5163875b",
        "75edcf17-43ae-46df-bc13-5f8a31490703",
    )[:turn_count]
    buffer = UserTurnBuffer()
    for turn_id in turn_ids:
        buffer.add_text("Words for this turn.", "en", turn_id)

    def persist(
        audio: bytes,
        text: str,
        language: str,
        client_turn_id: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn:
        return PersistedVoiceTurn(id=17, session_id="test-session")

    assembler = UserTurnAssembler(buffer, persist_client_turn=persist)
    forwarded: list[LLMContextFrame] = []

    async def collect(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if isinstance(frame, LLMContextFrame):
            forwarded.append(frame)

    monkeypatch.setattr(assembler, "push_frame", collect)

    async def scenario() -> None:
        for _ in range(2):
            await assembler.process_frame(
                LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
            )

    asyncio.run(scenario())
    assert len(forwarded) == 2
    assert forwarded[0].metadata["therapy.client_turn_ids"] == turn_ids
    assert forwarded[1].metadata["therapy.client_turn_ids"] == ()
