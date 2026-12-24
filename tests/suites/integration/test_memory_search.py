"""The assistant looks through earlier conversations itself, when the user has allowed it."""

import asyncio
import json
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import pytest
from pipecat.frames.frames import ErrorFrame, Frame, LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration.test_accounts_locked_speech import (
    _spoken_call,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy import extensions
from therapy.dialogue.text_turn import TextTurnService
from therapy.extensions import LLMRoute, ReplyPolicyOverride, WorkerPolicy
from therapy.inference.client import InferenceUnavailable
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.memory_search import MAX_SEARCHES, MemorySearch
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration

NOTHING = "No earlier conversation matches."
LAST_TIME = "What did we discuss last time?"
OPENING = (
    "Para dormir melhor, tente deixar as telas de lado uma hora antes, escurecer bem o quarto e "
    "acordar sempre no mesmo horário."
)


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
    app: ContextAssembler, past: dict[str, str], arguments: dict[str, Any]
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


def many(app: ContextAssembler, turns: list[str], summary: str | None) -> str:
    sid = app.store.create_session()
    for text in turns:
        app.store.add_turn(sid, "user", "voice", "en", text)
    app.store.end_session(sid, summary)
    return sid


CUSTODY = ["The custody hearing is on my mind.", *(f"Filler {n}." for n in range(8)), "The judge gave him the kids."]


@pytest.mark.parametrize(("pattern", "said", "summary", "title"), [
    ("meu pai", "Meu pai me bateu ontem.", "Violence at home from a parent.", "Semana ruim"),
    ("divorce", "Ele levou as crianças.", "The user talked about the divorce.", "Semana ruim"),
    ("aborto", "Fiz um aborto.", "The user visited a clinic.", "After the clinic visit"),
])
def test_one_mention_withholds_title_summary_and_words_together(
    app: ContextAssembler, pattern: str, said: str, summary: str, title: str
) -> None:
    sid = many(app, [said, "As crianças foram à clínica."], summary)
    with sqlite3.connect(app.store.db_path) as db:
        db.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, sid))
    app.model.add_boundary("never_initiate", pattern)
    note = app.assemble("Oi", app.store.create_session())["note"] or ""
    for told in (note, search(app, topic="Oi", query="crianças clínica")):
        assert summary not in told
        assert title not in told
        assert "crianças foram" not in told
        assert said not in told


@pytest.mark.parametrize("question", [LAST_TIME, "What did I say about violence at home?", "Oi"])
def test_a_mention_withholds_the_summary_from_every_question(app: ContextAssembler, question: str) -> None:
    many(app, ["Meu pai me bateu ontem.", "Foi horrível."], "The user described violence at home from a parent.")
    app.model.add_boundary("never_initiate", "meu pai")
    assert "violence at home" not in (app.assemble(question, app.store.create_session())["note"] or "")


def test_the_latest_words_leave_out_a_cancelled_plan(app: ContextAssembler) -> None:
    many(app, ["I am going to the recital tomorrow.", "My cat is called Biscuit."], None)
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "text", "en", "I cancelled the recital.")
    note = app.assemble("Hi", sid)["note"] or ""
    assert "Biscuit" in note
    assert "recital tomorrow" not in note


def test_a_protected_topic_the_word_index_spells_differently_is_found(app: ContextAssembler) -> None:
    many(app, ["Die Straße war leer.", "It was loud."], "The user had an argument.")
    app.model.add_boundary("never_initiate", "Straße")
    assert "It was loud" not in search(app, topic="Hi", query="loud")


@pytest.mark.parametrize("kind", ["never_store", "never_initiate"])
@pytest.mark.parametrize("summary", ["The user talked about the custody hearing.", "The user had a hard week.", None])
def test_a_conversation_that_named_a_protected_topic_is_never_quoted(
    app: ContextAssembler, kind: str, summary: str | None
) -> None:
    many(app, CUSTODY, summary)
    app.model.add_boundary(kind, "custody hearing")
    assert "gave him the kids" not in search(app, query="judge")
    assert "judge" not in (app.assemble("Hi", app.store.create_session())["note"] or "")


def test_a_forgotten_memory_does_not_come_back_from_its_conversation(app: ContextAssembler) -> None:
    sid = many(app, ["I moved to Lisbon."], "The user moved to Lisbon.")
    many(app, ["I baked bread."], "The user baked bread.")
    node = app.model.upsert_node("goal", "Move to Lisbon.", session_id=sid)
    assert node is not None
    assert app.model.delete_node(node)
    reopened = ContextAssembler(UserModel(app.model.data_dir), app.store, embedder=CrowdedEmbedder())
    for question in ("Hi", "What did I say about Lisbon?"):
        note = reopened.assemble(question, app.store.create_session())["note"] or ""
        assert "Lisbon" not in note
        assert "baked bread" in note
    assert "Lisbon" not in search(reopened, query="Lisbon")


def test_a_quote_or_title_does_not_restore_a_corrected_preference(app: ContextAssembler) -> None:
    many(app, ["I love running."], "The user loves running.")
    many(app, ["I no longer like running."], "They talked about hobbies.")
    found = search(app, query="running")
    assert "I love running" not in found
    assert "loves running" not in found


def test_a_common_word_does_not_hide_the_day_that_was_asked_for(app: ContextAssembler) -> None:
    chat(app, "My sister called me and we argued about the house for hours.", "Family news.", 9)
    many(app, ["Hello."] + ["My sister."] * 250, "Chat.")
    day = {"from_date": "2026-11-09", "to_date": "2026-11-09"}
    assert "argued about the house" in search(app, query="sister", **day)


def test_a_day_with_a_conversation_is_not_reported_as_empty(
    app: ContextAssembler, past: dict[str, str]
) -> None:
    day = {"from_date": "2026-11-16", "to_date": "2026-11-16"}
    unmatched = search(app, query="submarine", **day)
    assert "None" not in unmatched
    assert "job interview" in unmatched
    node = app.model.upsert_node("goal", "Work at the museum.", session_id=past["job"])
    assert node is not None
    app.model.edit_node(node, statement="Work at the library.")
    withheld = search(app, **day)
    assert "Monday 16 November 2026" in withheld
    assert "no summary is available" in withheld
    assert "interview" not in withheld
    assert "museu" not in withheld


def test_a_conversation_deleted_while_the_search_runs_is_not_returned(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    search(app, query="submarine")  # Embeds the summaries, so only the question is embedded below.
    embed = app.embedder.embed_query

    def slow(text: str) -> np.ndarray:
        app.store.delete_session(past["boat"])
        return embed(text)

    monkeypatch.setattr(app.embedder, "embed_query", slow)
    assert "sailboat" not in search(app, query="submarine")


def test_a_long_result_says_that_there_is_more(app: ContextAssembler) -> None:
    for day in range(1, 9):
        chat(app, "Oi.", f"Event {day}.", day)
    assert "3 more match" in search(app, from_date="2026-11-01")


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
        events: list[dict[str, Any]] = [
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
             "usage": {"input_tokens": 1, "output_tokens": 1}},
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
    # The user never got the first text, so the model must not believe it was said.
    [call] = called["content"]
    assert call["id"] == answered["content"][0]["tool_use_id"]
    assert "veleiro chamado Aurora" in answered["content"][0]["content"]


def test_a_routed_account_searches_too(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def routed(_account: str, _purpose: str) -> LLMRoute:
        return LLMRoute("anthropic", "claude-opus-5-5", api_key="fixture")

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=routed),))
    app.store.set_accessibility_preferences(memory_search="on")
    requests = _wire(monkeypatch, lambda n: (
        [{"type": "text", "text": "Must search."}, _asks("Aurora")] if n == 1
        else [{"type": "text", "text": "Aurora."}]
    ))
    assert _typed(app) == "Aurora."
    assert "veleiro chamado Aurora" in json.dumps(requests[1], ensure_ascii=False)
    assert "Must search" not in json.dumps(requests[1])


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


def test_a_reply_under_an_extension_policy_keeps_the_rules_and_gets_no_tool(
    app: ContextAssembler, past: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def policy(_: object) -> ReplyPolicyOverride:
        return ReplyPolicyOverride(requires_draft_qualification=False)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(reply_policy=policy),))
    app.store.set_accessibility_preferences(memory_search="on")
    requests = _wire(monkeypatch, lambda _: [{"type": "text", "text": "Oi."}])
    _typed(app, LAST_TIME)
    assert "tools" not in requests[0]
    assert "immediately preceding conversation" in json.dumps(requests[0])


def _voice_frames(monkeypatch: pytest.MonkeyPatch, search: MemorySearch) -> list[Frame]:
    """What the voice service pushes for one reply, through its own event loop."""
    service = cast(Any, pipeline.make_llm_service())
    pushed: list[Frame] = []

    async def offered(_: str) -> MemorySearch:
        return search

    async def push(frame: Frame, *_: object) -> None:
        pushed.append(frame)

    service.memory_search = offered
    monkeypatch.setattr(service, "push_frame", push)

    async def reply() -> None:
        await service._process_context(LLMContext(messages=[
            {"role": "system", "content": "Prompt."}, {"role": "user", "content": "barco?"},
        ]))
        await service.cleanup()

    asyncio.run(reply())
    return pushed


def _spoken(frames: list[Frame]) -> str:
    return "".join(frame.text for frame in frames if isinstance(frame, LLMTextFrame))


@pytest.mark.parametrize(("failures", "status", "ending"), [
    (1, 529, " É Aurora."), (2, 529, " É Aurora."), (2, 400, " Perdi as palavras."),
])
def test_a_provider_error_after_a_search_is_retried_and_admitted_only_when_it_stands(
    monkeypatch: pytest.MonkeyPatch, failures: int, status: int, ending: str
) -> None:
    _wire(monkeypatch, lambda n: (
        [{"type": "text", "text": OPENING}, _asks("Aurora")] if n == 1
        else [{"type": "text", "text": "É Aurora."}]
    ))
    answer = httpx.AsyncHTTPTransport.handle_async_request
    waits: list[None] = []
    calls = 0

    async def flaky(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if 1 < calls <= 1 + failures:
            return httpx.Response(status, request=request, json={
                "type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"},
            })
        return await answer(transport, request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", flaky)

    async def found(_: object) -> str:
        return "Aurora"

    frames = _voice_frames(monkeypatch, MemorySearch(
        found, apology="Perdi as palavras.", restart_wait=lambda: waits.append(None),
    ))
    assert _spoken(frames) == OPENING + ending
    assert not any(isinstance(frame, ErrorFrame) for frame in frames)
    assert len(waits) == 2 if status == 400 else len(waits) >= 1


@pytest.mark.parametrize("cut", ["thinking", "first words"])
def test_a_follow_up_that_breaks_before_it_is_heard_ends_with_the_apology(
    monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    requests = _wire(monkeypatch, lambda n: (
        [{"type": "text", "text": OPENING}, _asks("Aurora")] if n == 1
        else [{"type": "thinking", "thinking": "", "signature": "signed"}] if cut == "thinking"
        else [{"type": "text", "text": "É Aurora."}]
    ))
    answer = httpx.AsyncHTTPTransport.handle_async_request

    async def cut_short(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        response = await answer(transport, request)
        if len(requests) == 1:
            return response
        whole, error = response.text, {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
        kept = whole[: whole.index("event: message_delta")]
        return httpx.Response(200, headers=response.headers, request=request,
                              text=f"{kept}event: error\ndata: {json.dumps(error)}\n\n")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", cut_short)

    async def found(_: object) -> str:
        return "Aurora"

    frames = _voice_frames(monkeypatch, MemorySearch(found, apology="Perdi as palavras."))
    assert _spoken(frames) == f"{OPENING} Perdi as palavras."


def test_the_wait_for_a_first_word_starts_again_after_a_search(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = cast(Any, object.__new__(pipeline._ForegroundReplyFinalizer))  # pyright: ignore[reportPrivateUsage]
    armed: list[None] = []
    monkeypatch.setattr(reply, "_arm_deadline", lambda: armed.append(None))
    now = time.monotonic()
    reply._active = True
    reply._started_at = reply._first_word_started_at = now - 30
    reply._last_provider_text_at = now - 5
    assert reply._deadline_due_at() < now + 6
    reply.wait_for_first_word_again()
    assert reply._deadline_due_at() > now + 40
    assert armed


def _spoken_reply(search: MemorySearch | None) -> str:
    async def speak() -> str:
        service = cast(Any, pipeline.make_llm_service())

        async def offered(_: str) -> MemorySearch | None:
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
         {"type": "text", "text": OPENING}, _asks("Aurora")] if n == 1
        else [{"type": "text", "text": "É Aurora."}]
    ))

    async def look(arguments: Any) -> str:
        return app.search_conversations(arguments, topic="", session_id=app.store.create_session())

    assert _spoken_reply(MemorySearch(look)) == f"{OPENING} É Aurora."
    called, answered = requests[1]["messages"][-2:]
    assert [block["type"] for block in called["content"]] == ["thinking", "text", "tool_use"]
    assert called["content"][0]["signature"] == "signed"
    assert called["content"][2]["input"] == {"query": "Aurora"}
    assert "veleiro chamado Aurora" in answered["content"][0]["content"]


@pytest.mark.parametrize("notes", [1, 2])
def test_a_note_the_model_writes_itself_before_searching_is_not_spoken(
    monkeypatch: pytest.MonkeyPatch, notes: int
) -> None:
    requests = _wire(monkeypatch, lambda n: (
        [{"type": "text", "text": "Nothing in context; must search."}, _asks("Aurora")] if n <= notes
        else [{"type": "text", "text": "É Aurora."}]
    ))

    async def look(_: object) -> str:
        return "Aurora"

    assert _spoken_reply(MemorySearch(look)) == "É Aurora."
    assert "must search" not in json.dumps(requests[-1])


def test_a_short_reply_without_a_search_is_spoken_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    _wire(monkeypatch, lambda _: [{"type": "text", "text": "Oi!"}])

    async def look(_: object) -> str:
        raise AssertionError

    assert _spoken_reply(MemorySearch(look)) == "Oi!"


def test_a_failed_search_is_admitted_instead_of_ending_the_spoken_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _wire(monkeypatch, lambda n: (
        [_asks("Aurora")] if n == 1 else [{"type": "text", "text": "Não consegui procurar."}]
    ))

    async def broken(_: Any) -> str:
        raise sqlite3.OperationalError("database is locked")

    assert _spoken_reply(MemorySearch(broken)) == "Não consegui procurar."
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
            look = await llm.memory_search("Como se chama meu barco?")
            found.append(await look.run({"query": "Aurora"}) if look else None)
            if look:
                assert look.apology
                assert look.restart_wait.__name__ == "wait_for_first_word_again"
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
