import ast
import asyncio
from pathlib import Path
from typing import Literal

import pytest

from tests.suites.integration.test_voice_turn_pipeline import (
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.text_turn import TextTurnService
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore


@pytest.mark.parametrize("carrier", ["http", "data-channel"])
def test_stored_text_passes_true_to_the_real_assembler(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    carrier: Literal["http", "data-channel"],
) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    topic = "I would like to discuss lunch."
    assembled: list[tuple[str, bool]] = []
    real_assemble = ContextAssembler.assemble
    store = MemoryStore(data_dir)
    model = UserModel(data_dir)

    def observe_assembly(
        self: ContextAssembler,
        text: str,
        session_id: str,
        *,
        require_stored_session: bool = False,
    ) -> TurnContext:
        result = real_assemble(
            self, text, session_id, require_stored_session=require_stored_session
        )
        if text == topic:
            assert store.has_session(session_id)
            assembled.append((session_id, require_stored_session))
        return result

    monkeypatch.setattr(ContextAssembler, "assemble", observe_assembly)

    if carrier == "http":
        assembler = ContextAssembler(model, store, embedder=AcceptanceEmbedding())
        service = TextTurnService(store=store, model=model, context=assembler)
        reply = asyncio.run(service.turn(topic, "en"))
        assert reply.reply
    else:
        monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)

        async def send(handler: _AppMessageHandler, transport: object) -> None:
            await handler(
                transport, {"type": "user_text", "text": topic}, "test-client"
            )

        with finalizing_runner(5.0) as runner:
            _run_bot_with_delivery(monkeypatch, send, runner=runner)

    [(session, flag)] = assembled
    assert session
    assert flag is True


@pytest.mark.parametrize(
    "path", ["dialogue/text_turn.py", "integrations/pipecat/pipeline.py"]
)
def test_stored_assembly_names_its_keyword_at_the_thread_boundary(
    repo_root: Path, path: str
) -> None:
    source = repo_root / "src" / "therapy" / path
    calls = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_in_thread"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Attribute)
        and node.args[1].attr == "assemble"
    ]
    assert calls
    assert all(keyword.arg is not None for call in calls for keyword in call.keywords)
    stored_calls = [call for call in calls if call.keywords]
    assert len(stored_calls) == 1
    [flag] = stored_calls[0].keywords
    assert flag.arg == "require_stored_session"
    assert isinstance(flag.value, ast.Constant)
    assert flag.value.value is True
