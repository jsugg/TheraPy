"""The latest conversations reach the model on every turn, however it is phrased."""

import asyncio
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy import extensions
from therapy.extensions import LLMRoute, WorkerPolicy
from therapy.inference.client import InferenceUnavailable
from therapy.knowledge.context import RECENT_MARKER, ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

QUESTIONS = [
    "Can you remind me what we discussed yesterday?",
    "Can you summarize our last chat?",
    "Do you remember what I told you yesterday about my sister?",
    "What did we talk about on Monday?",
    "What did we talk about two days ago?",
    "What do you remember from our previous chats?",
    "Tell me about our past conversations",
    "Let's continue where we left off yesterday",
    "O que a gente conversou ontem?",
    "Lembra do nosso último papo?",
    "Você consegue lembrar da nossa conversa de ontem?",
    "Me conta o que você lembra das nossas conversas",
    "¿Qué te dije ayer?",
    "¿Recuerdas lo que te conté ayer?",
    "What did we discuss last time?",
    "Você lembra dos nossos últimos dois papos?",
    "Can you access my past chats?",
    "Hi",
]


@pytest.fixture
def app(tmp_path: Path) -> ContextAssembler:
    return ContextAssembler(
        UserModel(tmp_path), MemoryStore(tmp_path), embedder=CrowdedEmbedder()
    )


def chat(
    app: ContextAssembler,
    summary: str | None,
    *,
    said: str = "Hello.",
    title: str | None = None,
    started: datetime | None = None,
) -> str:
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "text", "en", said)
    app.store.end_session(sid, summary)
    with sqlite3.connect(app.store.db_path) as db:
        db.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, sid))
        if started is not None:
            db.execute(
                "UPDATE sessions SET started_at = ? WHERE id = ?", (started.isoformat(), sid)
            )
    return sid


def note(app: ContextAssembler, question: str = "Hi", sid: str | None = None) -> str:
    return app.assemble(question, sid or app.store.create_session())["note"] or ""


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_last_two_conversations_are_there_however_the_question_is_phrased(
    app: ContextAssembler, question: str
) -> None:
    chat(app, "The user planned an astronomy trip.")
    chat(app, "The user repaired a violin.")
    chat(app, "The user baked rye bread.")
    text = note(app, question)
    assert text.index("rye bread") < text.index("violin") < text.index("astronomy trip")


@pytest.mark.parametrize(
    "question",
    ["What did we talk about on Monday?", "What did we talk about last night?", "¿De qué hablamos el lunes?"],
)
def test_an_unparsed_day_is_never_presented_as_the_last_conversation(
    app: ContextAssembler, question: str
) -> None:
    chat(app, "The user repaired a violin.")
    assert "immediately preceding conversation" not in note(app, question)


def test_dates_are_local_and_name_the_weekday(app: ContextAssembler) -> None:
    with sqlite3.connect(app.store.db_path) as db:
        db.execute("UPDATE proactivity_settings SET timezone = 'America/Sao_Paulo'")
    chat(app, "The user repaired a violin.", started=datetime(2026, 12, 21, 1, 30, tzinfo=UTC))
    text = note(app)
    assert "Saturday 19 December 2026" not in text
    assert "Saturday 20" not in text
    assert "Sunday 20 December 2026, 22:30" in text
    now = datetime.now(ZoneInfo("America/Sao_Paulo"))
    assert f"It is now {now:%A %d %B %Y}" in text


def test_a_conversation_still_being_summarised_shows_the_users_latest_words(
    app: ContextAssembler,
) -> None:
    chat(app, None, said="My cat Biscuit is ill.")
    assert "My cat Biscuit is ill." in note(app)


def test_empty_and_deleted_conversations_are_left_out(app: ContextAssembler) -> None:
    kept = chat(app, "The user repaired a violin.")
    gone = chat(app, "The user baked rye bread.")
    app.store.delete_session(gone)
    app.store.end_session(app.store.create_session(), None)
    text = note(app)
    assert "violin" in text
    assert "rye" not in text
    assert text.count("\n1. ") == 1
    assert "\n2. " not in text
    assert kept not in text


@pytest.mark.parametrize("kind", ["never_store", "never_initiate"])
def test_a_protected_topic_stays_out_of_summaries_titles_and_latest_words(
    app: ContextAssembler, kind: str
) -> None:
    chat(app, None, said="The custody hearing went badly.")
    chat(app, "The user discussed the custody hearing.", title="Custody hearing")
    app.model.add_boundary(kind, "custody hearing")
    assert "custody hearing" not in note(app).lower()


def test_a_protected_topic_returns_when_the_user_raises_it(app: ContextAssembler) -> None:
    chat(app, "The user discussed the custody hearing.")
    app.model.add_boundary("never_initiate", "custody hearing")
    assert "discussed the custody hearing" in note(app, "What did I say about the custody hearing?")


def test_a_summary_behind_a_corrected_fact_is_withheld(app: ContextAssembler) -> None:
    sid = chat(app, "The user moved to Lisbon.", title="Lisbon")
    node = app.model.upsert_node("goal", "Move to Lisbon.", session_id=sid)
    assert node is not None
    app.model.edit_node(node, statement="Move to Porto.")
    text = note(app)
    assert "Lisbon" not in text
    assert "no summary is available" in text


def test_a_plan_the_user_later_cancelled_is_not_repeated(app: ContextAssembler) -> None:
    chat(app, "The recital is tomorrow. The user likes the piano.")
    chat(app, None, said="I cancelled the recital.")
    text = note(app)
    assert "recital is tomorrow" not in text
    assert "likes the piano" in text


def test_it_survives_a_recall_the_embedder_cannot_answer(app: ContextAssembler) -> None:
    def down(_: str) -> np.ndarray:
        raise InferenceUnavailable("deadline")

    chat(app, "The user repaired a violin.")
    app.embedder.embed_query = down  # type: ignore[method-assign]
    assert "violin" in note(app, "How is my violin?")


def test_a_slow_embedder_still_leaves_time_for_it_in_a_live_turn(app: ContextAssembler) -> None:
    from therapy.integrations.pipecat.pipeline import (
        _recall_note_within,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge import embeddings

    def slow(_: str) -> np.ndarray:
        ends_at = embeddings._RECALL_ENDS_AT.get()  # pyright: ignore[reportPrivateUsage]
        assert ends_at is not None
        time.sleep(max(0.0, ends_at - time.monotonic()))
        raise InferenceUnavailable("deadline")

    chat(app, "The user repaired a violin.")
    current = app.store.create_session()
    app.embedder.embed_query = slow  # type: ignore[method-assign]

    async def recall() -> str | None:
        return (await asyncio.to_thread(app.assemble, "How is my violin?", current))["note"]

    answered, text = asyncio.run(_recall_note_within(
        1.5, recall, operation="turn", priority="live_recall", session_id=current,
    ))
    assert answered
    assert "violin" in (text or "")


def test_twenty_ordinary_conversations_keep_their_summaries(app: ContextAssembler) -> None:
    now = datetime.now(UTC)
    for age in range(25, 0, -1):
        chat(app, f"Event{age}. " + "x" * 480, started=now - timedelta(days=age))
    text = note(app)
    assert "Event20." in text
    assert "Event21." not in text


def test_past_its_room_the_block_keeps_titles_and_always_two_summaries(app: ContextAssembler) -> None:
    now = datetime.now(UTC)
    for age in range(20, 0, -1):
        chat(app, f"Event{age}. " + "word " * 1_000, title=f"Chat {age}", started=now - timedelta(days=age))
    block = note(app).split(RECENT_MARKER)[1]
    assert "Event7." in block
    assert "Event9." not in block
    assert '"Chat 20"' in block
    assert len(block) < 14_500
    app.local_model = True
    block = note(app).split(RECENT_MARKER)[1]
    assert "Event2." in block
    assert "Event3." not in block
    assert '"Chat 5"' in block
    assert len(block) < 2_500


def test_an_account_routed_to_a_hosted_model_gets_the_full_room_beside_a_local_default(
    app: ContextAssembler, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    for age in range(5, 0, -1):
        chat(app, f"Event{age}. " + "word " * 200, started=now - timedelta(days=age))
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    local = ContextAssembler(app.model, app.store, embedder=app.embedder)
    assert "Event5." not in note(local)

    def resolve(_account: str, _purpose: str) -> LLMRoute:
        raise AssertionError("recall asked for a route")

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve),))
    routed = ContextAssembler(app.model, app.store, embedder=app.embedder)
    assert "Event5." in note(routed)


def test_reopening_an_older_conversation_keeps_the_newer_ones_in_view(app: ContextAssembler) -> None:
    older = chat(app, "The user repaired a violin.")
    chat(app, "The user baked rye bread.")
    text = note(app, sid=older)
    assert "rye bread" in text
    assert "violin" not in text


def test_a_first_conversation_has_no_such_section(app: ContextAssembler) -> None:
    assert RECENT_MARKER not in note(app)
