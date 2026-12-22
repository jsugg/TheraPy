"""The assistant looks through earlier conversations itself, when the user has allowed it."""

import asyncio
import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration.test_accounts_locked_speech import (
    _spoken_call,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy.dialogue.text_turn import TextTurnService
from therapy.inference.client import InferenceUnavailable
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.memory_search import MAX_SEARCHES, MemorySearch
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration

NOTHING = "No earlier conversation matches."


@pytest.fixture
def app(data_dir: Path) -> ContextAssembler:
    return ContextAssembler(
        UserModel(data_dir), MemoryStore(data_dir), embedder=CrowdedEmbedder()
    )


def chat(app: ContextAssembler, said: str, summary: str, day: int) -> str:
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "voice", "pt", said)
    app.store.add_turn(sid, "assistant", "voice", "pt", "Entendi, obrigada.")
    app.store.end_session(sid, summary)
    with sqlite3.connect(app.store.db_path) as db:
        db.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?",
            (datetime(2026, 11, day, 18, tzinfo=UTC).isoformat(), sid),
        )
    return sid


@pytest.fixture
def past(app: ContextAssembler) -> dict[str, str]:
    return {
        "boat": chat(app, "Comprei um veleiro chamado Aurora.", "The user bought a sailboat.", 3),
        "sister": chat(app, "Briguei com a Marta.", "The user argued with their sister.", 9),
        "job": chat(app, "Fiz a entrevista no museu.", "The user had a job interview.", 16),
    }


def search(app: ContextAssembler, topic: str = "Lembra?", **arguments: object) -> str:
    return app.search_conversations(arguments, topic=topic, session_id=app.store.create_session())


def test_it_finds_by_the_users_own_words_by_summary_and_by_day(
    app: ContextAssembler, past: dict[str, str]
) -> None:
    named = search(app, query="Aurora")
    assert "Tuesday 03 November 2026" in named
    assert "bought a sailboat" in named
    assert '"Comprei um veleiro chamado Aurora."' in named
    assert "sister" not in named
    assert "argued with their sister" in search(app, query="sister")
    monday = search(app, from_date="2026-11-09", to_date="2026-11-09")
    assert "argued with their sister" in monday
    assert "interview" not in monday
    since = search(app, from_date="2026-11-09")
    assert since.index("interview") < since.index("sister")
    assert "Marta" in search(app, query="Marta museu", to_date="2026-11-10")
    assert "museu" not in search(app, query="Marta museu", to_date="2026-11-10")


@pytest.mark.parametrize("arguments", [
    {"from_date": "2026-12-01"}, {"query": "Aurora", "from_date": "2026-12-01"},
])
def test_it_says_when_nothing_matches(
    app: ContextAssembler, past: dict[str, str], arguments: dict[str, object]
) -> None:
    assert search(app, **arguments) == NOTHING


@pytest.mark.parametrize("query", ["submarine", '" OR *'])
def test_a_merely_similar_conversation_is_offered_as_possibly_unrelated(
    app: ContextAssembler, past: dict[str, str], query: str
) -> None:
    assert search(app, query=query).startswith("No earlier conversation contains those words.")


def test_an_unreadable_date_is_explained_to_the_model(app: ContextAssembler, past: dict[str, str]) -> None:
    assert "YYYY-MM-DD" in search(app, from_date="last Monday")


@pytest.mark.parametrize("kind", ["never_store", "never_initiate"])
def test_a_protected_topic_is_not_found(app: ContextAssembler, past: dict[str, str], kind: str) -> None:
    app.model.add_boundary(kind, "Marta")
    assert "Marta" not in search(app, query="Marta")
    app.model.add_boundary(kind, "sister")
    found = search(app, from_date="2026-11-09", to_date="2026-11-09")
    assert "argued" not in found


def test_corrected_and_deleted_conversations_are_not_found(
    app: ContextAssembler, past: dict[str, str]
) -> None:
    node = app.model.upsert_node("goal", "Work at the museum.", session_id=past["job"])
    assert node is not None
    app.model.edit_node(node, statement="Work at the library.")
    app.store.delete_session(past["boat"])
    found = search(app, query="museu Aurora")
    assert "interview" not in found
    assert "museu" not in found
    assert "sailboat" not in found
    assert "Aurora" not in found


def test_words_still_work_while_the_embedder_is_down(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(_: str) -> np.ndarray:
        raise InferenceUnavailable("deadline")

    monkeypatch.setattr(app.embedder, "embed_query", down)
    assert "sailboat" in search(app, query="sailboat")
    assert search(app, query="submarine") == NOTHING


def test_the_phrase_rules_step_aside_only_while_the_model_can_search(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def ruled() -> bool:
        note = app.assemble("What did we discuss last time?", app.store.create_session())["note"]
        return "immediately preceding conversation" in (note or "")

    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    assert ruled()
    app.store.set_accessibility_preferences(memory_search="on")
    assert not ruled()
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    assert ruled()


def _asks(query: str) -> dict[str, object]:
    return {"type": "tool_use", "id": "toolu_1", "name": "search_past_conversations", "input": {"query": query}}


def _wire(
    monkeypatch: pytest.MonkeyPatch, answers: Callable[[int], list[dict[str, object]]]
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []

    async def transport(_: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        content = answers(len(requests))
        stop = "tool_use" if any(block["type"] == "tool_use" for block in content) else "end_turn"
        message = {
            "id": "msg", "type": "message", "role": "assistant", "model": body["model"],
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        if not body.get("stream"):
            return httpx.Response(200, json={**message, "content": content, "stop_reason": stop})
        events: list[dict[str, object]] = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}}
        ]
        for index, block in enumerate(content):
            if block["type"] == "text":
                start: dict[str, object] = {"type": "text", "text": ""}
                delta: dict[str, object] = {"type": "text_delta", "text": block["text"]}
            elif block["type"] == "thinking":
                start = {"type": "thinking", "thinking": "", "signature": ""}
                delta = {"type": "signature_delta", "signature": block["signature"]}
            else:
                start = {**block, "input": {}}
                delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            events += [
                {"type": "content_block_start", "index": index, "content_block": start},
                {"type": "content_block_delta", "index": index, "delta": delta},
                {"type": "content_block_stop", "index": index},
            ]
        events += [
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
             "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    monkeypatch.delenv("THERAPY_LLM_API_KEY_FILE", raising=False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    return requests


def _typed(app: ContextAssembler, text: str = "Como se chama meu barco?") -> str:
    service = TextTurnService(store=app.store, model=app.model, context=app)
    return asyncio.run(service.turn(text, "pt")).reply


def test_a_typed_question_is_answered_from_what_the_search_found(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    app.store.set_accessibility_preferences(memory_search="on")
    requests = _wire(monkeypatch, lambda n: (
        [{"type": "text", "text": "Um momento."}, _asks("Aurora")] if n == 1
        else [{"type": "text", "text": "Aurora."}]
    ))
    assert _typed(app) == "Aurora."
    first, second = requests
    assert [tool["name"] for tool in first["tools"]] == ["search_past_conversations"]
    called, answered = second["messages"][-2:]
    assert called["content"][-1]["id"] == answered["content"][0]["tool_use_id"]
    assert "veleiro chamado Aurora" in answered["content"][0]["content"]


def test_switched_off_the_model_is_offered_nothing(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _wire(monkeypatch, lambda _: [{"type": "text", "text": "Oi."}])
    assert not app.store.get_memory_search()
    assert _typed(app) == "Oi."
    app.store.set_accessibility_preferences(memory_search="on")
    app.store.set_accessibility_preferences(memory_search="off")
    assert _typed(app) == "Oi."
    assert all("tools" not in request for request in requests)


def test_a_model_that_keeps_searching_has_to_answer(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    app.store.set_accessibility_preferences(memory_search="on")
    requests = _wire(monkeypatch, lambda n: (
        [_asks("Aurora")] if n <= MAX_SEARCHES else [{"type": "text", "text": "Aurora."}]
    ))
    assert _typed(app) == "Aurora."
    assert len(requests) == MAX_SEARCHES + 1
    assert requests[-1]["tool_choice"] == {"type": "none"}
    assert "tool_choice" not in requests[-2]


def _spoken_reply(search: MemorySearch | None) -> str:
    async def speak() -> str:
        service = cast(Any, pipeline.make_llm_service())

        async def offered() -> MemorySearch | None:
            return search

        service.memory_search = offered
        try:
            stream = await service._create_message_stream(service._client.beta.messages.create, {
                "model": "claude-opus-5-5", "max_tokens": 100, "stream": True,
                "messages": [{"role": "user", "content": "Como se chama meu barco?"}],
            })
            kinds: list[str] = []
            text = ""
            async for event in stream:
                if event.type == "content_block_start":
                    kinds.append(event.content_block.type)
                elif event.type == "content_block_delta":
                    text += event.delta.text
            assert set(kinds) == {"text"}
            return text
        finally:
            await service._client.close()

    return asyncio.run(speak())


def test_a_spoken_reply_searches_without_showing_its_calls(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _wire(monkeypatch, lambda n: (
        [{"type": "thinking", "thinking": "", "signature": "signed"},
         {"type": "text", "text": "Deixa eu ver."}, _asks("Aurora")] if n == 1
        else [{"type": "text", "text": "É Aurora."}]
    ))

    async def look(arguments: Any) -> str:
        return app.search_conversations(arguments, topic="", session_id=app.store.create_session())

    assert _spoken_reply(look) == "Deixa eu ver. É Aurora."
    called, answered = requests[1]["messages"][-2:]
    assert [block["type"] for block in called["content"]] == ["thinking", "text", "tool_use"]
    assert called["content"][0]["signature"] == "signed"
    assert called["content"][2]["input"] == {"query": "Aurora"}
    assert "veleiro chamado Aurora" in answered["content"][0]["content"]


def test_a_failed_search_is_admitted_instead_of_ending_the_spoken_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _wire(monkeypatch, lambda n: (
        [_asks("Aurora")] if n == 1 else [{"type": "text", "text": "Não consegui procurar."}]
    ))

    async def broken(_: Any) -> str:
        raise sqlite3.OperationalError("database is locked")

    assert _spoken_reply(broken) == "Não consegui procurar."
    assert "unavailable" in requests[1]["messages"][-1]["content"][0]["content"]


@pytest.mark.parametrize("setting", ["on", "off"])
def test_a_live_call_hands_the_model_its_own_accounts_search(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    app.store.set_accessibility_preferences(memory_search=cast(Any, setting))
    found: list[str | None] = []
    real_process = pipeline.DeterministicTestLLM.process_frame

    async def heard(llm: Any, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMContextFrame) and llm.memory_search is not None:
            look = await llm.memory_search()
            found.append(await look({"query": "Aurora"}) if look else None)
        await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "memory_search", None, raising=False)
    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", heard)
    monkeypatch.setattr(pipeline, "run_bot", partial(pipeline.run_bot))
    _spoken_call(monkeypatch, [True], said="Como se chama meu barco?")
    assert found
    if setting == "on":
        assert all(text and "Aurora" in text for text in found)
    else:
        assert found == [None] * len(found)
