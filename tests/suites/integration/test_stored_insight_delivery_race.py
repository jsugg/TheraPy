from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest

from tests.suites.integration.test_insight_delivery_after_deletion import (
    _proposal,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.insight import DeliveredInsight


class _RecallFinished(BaseException):
    pass


@pytest.mark.parametrize("caller", ["http", "data-channel"])
@pytest.mark.parametrize("first_commit", ["delete", "bind"])
def test_stored_text_delivery_and_deletion_are_serialized_at_the_binding_write(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, caller: str, first_commit: str
) -> None:
    store, model, service, _, _, _ = _proposal(data_dir)
    selected = threading.Event()
    deleting = threading.Event()
    binding = threading.Event()
    deleted = threading.Event()
    target: list[str] = []
    reflections: list[DeliveredInsight | None] = []
    contracts: list[bool] = []
    original_connect = service._connect  # pyright: ignore[reportPrivateUsage]
    original_deliver = service.next_for_topic
    original_assemble = ContextAssembler.assemble

    @contextmanager
    def connection() -> Generator[sqlite3.Connection, None, None]:
        with original_connect() as db:

            def traced(sql: str) -> None:
                if "UPDATE pending_insights SET state = 'delivered'" in sql:
                    binding.set()

            db.set_trace_callback(traced)
            yield db

    def deliver(
        topic: str,
        session_id: str,
        *,
        adjacent_claim_ids: object = None,
        require_stored_session: bool = False,
    ) -> DeliveredInsight | None:
        target.append(session_id)
        contracts.append(require_stored_session)
        if require_stored_session:
            result = original_deliver(
                topic,
                session_id,
                adjacent_claim_ids=adjacent_claim_ids,  # type: ignore[arg-type]
                require_stored_session=True,
            )
        else:
            result = original_deliver(
                topic, session_id, adjacent_claim_ids=adjacent_claim_ids  # type: ignore[arg-type]
            )
        reflections.append(result)
        return result

    original_commit_delivery = service.commit_delivery

    def commit_deferred_delivery(
        insight_id: str,
        delivery_token: str,
        session_id: str,
        *,
        require_stored_session: bool = False,
        expected_generation: str | None = None,
        delivery_turn_id: int | None = None,
    ) -> bool:
        if first_commit == "delete":
            selected.set()
            assert deleting.wait(3.0)
        committed = original_commit_delivery(
            insight_id,
            delivery_token,
            session_id,
            require_stored_session=require_stored_session,
            expected_generation=expected_generation,
            delivery_turn_id=delivery_turn_id,
        )
        if not committed:
            reflections[-1] = None
        if first_commit == "bind":
            selected.set()
            assert deleted.wait(3.0)
        return committed

    def assemble(
        self: ContextAssembler,
        topic: str,
        session_id: str,
        *,
        require_stored_session: bool = False,
    ) -> TurnContext:
        if not topic:
            return original_assemble(self, topic, session_id)
        self.insights = service
        if require_stored_session:
            result = original_assemble(
                self, topic, session_id, require_stored_session=True
            )
        else:
            result = original_assemble(self, topic, session_id)
        assert result["insight"] == reflections[-1]
        return result

    monkeypatch.setattr(service, "_connect", connection)
    monkeypatch.setattr(service, "commit_delivery", commit_deferred_delivery)
    monkeypatch.setattr(service, "next_for_topic", deliver)
    monkeypatch.setattr(ContextAssembler, "assemble", assemble)

    def erase() -> None:
        assert selected.wait(3.0)
        assert len(target) == 1
        with store._connect() as db:  # pyright: ignore[reportPrivateUsage]
            if first_commit == "delete":

                def hold() -> int:
                    deleting.set()
                    assert binding.wait(3.0)
                    return 0

                db.create_function("binding_attempted", 0, hold)
                db.execute("""CREATE TEMP TRIGGER hold_delete BEFORE DELETE ON sessions
                              BEGIN SELECT binding_attempted(); END""")
            assert store.delete_session(target[0])
        deleted.set()

    if caller != "http":
        from pipecat.frames.frames import (
            Frame,
            LLMContextFrame,
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
        )
        from pipecat.processors.frame_processor import FrameDirection

        from tests.suites.integration.test_voice_turn_pipeline import (
            _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
            _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
            _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
        )
        from therapy.integrations.pipecat import pipeline

        class _ReflectingTestLLM(pipeline.DeterministicTestLLM):
            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                if isinstance(frame, LLMContextFrame):
                    ins = reflections[-1] if reflections else None
                    spoken = ins["reflection"] if ins is not None else "Acknowledged."
                    await self.push_frame(LLMFullResponseStartFrame())
                    await self.push_frame(LLMTextFrame(text=spoken))
                    await self.push_frame(LLMFullResponseEndFrame())
                    return
                await super().process_frame(frame, direction)

        with ThreadPoolExecutor(max_workers=1) as other:
            erasing = other.submit(erase)
            monkeypatch.setenv("THERAPY_TEST_MODE", "1")
            monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
            monkeypatch.setattr(pipeline, "make_llm_service", _ReflectingTestLLM)

            async def send(handler: _AppMessageHandler, transport: object) -> None:
                await handler(
                    transport, {"type": "user_text", "text": "lunch"}, "test-client"
                )

            with finalizing_runner(5.0) as runner, suppress(_RecallFinished):
                _run_bot_with_delivery(monkeypatch, send, runner=runner)
            erasing.result(timeout=4.0)
    else:
        with ThreadPoolExecutor(max_workers=1) as other:
            erasing = other.submit(erase)

            class _StubResponder:
                async def respond(
                    self, text: str, context: TurnContext, **_kwargs: object
                ) -> str:
                    del text
                    ins = context.get("insight")
                    return ins["reflection"] if ins is not None else "Acknowledged."

            context = ContextAssembler(model, store, embedder=AcceptanceEmbedding())
            text = TextTurnService(
                store=store, model=model, context=context, responder=_StubResponder()
            )
            asyncio.run(text.turn("lunch", "en"))
            erasing.result(timeout=4.0)

    assert not store.has_session(target[0])
    [row] = service.list()
    assert row["delivery_session_id"] is None
    assert contracts == [True]
    if first_commit == "delete":
        assert reflections == [None]
        assert row["state"] == "queued"
        assert row["delivery_token"] is None
        assert service.history(row["id"]) == []
    else:
        assert reflections[0] is not None
        assert row["state"] == "delivered"
        assert row["delivered_at"] is not None
