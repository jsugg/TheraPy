from __future__ import annotations

import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from therapy.database import open_database_path
from therapy.dialogue.outreach import ProactivityService
from therapy.knowledge import research
from therapy.knowledge.embeddings import EmbeddingMetadata
from therapy.knowledge.research import ResearchKB, SearchResult
from therapy.knowledge.user_model import UserModel


class ConceptEmbedder:
    metadata = EmbeddingMetadata("digest-test", "v1", 3)

    def __init__(self) -> None:
        self.queries: list[str] = []

    @staticmethod
    def vector(text: str) -> np.ndarray:
        return np.asarray(
            [float(word in text.casefold()) for word in ("task", "sleep", "sensory")],
            dtype=np.float32,
        )

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self.vector(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        self.queries.append(text)
        return self.vector(text)


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch) -> ConceptEmbedder:
    backend = ConceptEmbedder()

    def backend_for(data_dir: Path) -> ConceptEmbedder:
        return backend

    monkeypatch.setattr(research, "backend_for", backend_for)
    return backend


def _digest(model: UserModel, *, period: str = "2026-W29") -> tuple[str, str]:
    service = ProactivityService(model.data_dir, model=model)
    service.update_settings(
        "digest",
        enabled=True,
        timezone="UTC",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="18:00",
        schedule_day=6,
        frequency="weekly",
        topic=None,
    )
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    job_id = service.enqueue(
        "digest", now, idempotency_key="test-digest", payload={"period": period}
    )
    job = service.deliver(job_id, now=now)
    digests = service.digests()
    return job["state"], str(digests[0]["content"]) if digests else ""


def _pending(model: UserModel) -> str:
    statement = "A written checklist makes transitions easier."
    node_id: int | None = None
    for index in range(3):
        node_id = model.upsert_node(
            "pattern", statement, session_id=f"s{index}", evidence_key=f"e{index}"
        )
    assert node_id is not None
    assert model.propose(node_id)
    return statement


def test_weekly_digest_can_suggest_reading_without_pending_insights(
    tmp_path: Path, embedder: ConceptEmbedder
) -> None:
    model = UserModel(tmp_path)
    pattern = "Starting a task is easier alongside someone."
    model.add_user_statement("pattern", pattern)
    kb = ResearchKB(tmp_path)
    kb.ingest("Body doubling", "Brown 2021", "Task initiation with company.")

    state, content = _digest(model)

    assert state == "delivered"
    assert "Suggested reading" in content
    assert "Body doubling" in content
    assert "Brown 2021" in content
    assert "#section-document-block-1" in content
    assert embedder.queries == [pattern]


@pytest.mark.parametrize(
    "status", ["observation", "proposed", "rejected", "superseded", "deleted"]
)
def test_only_confirmed_patterns_are_used_for_readings(
    tmp_path: Path, embedder: ConceptEmbedder, status: str
) -> None:
    model = UserModel(tmp_path)
    confirmed = "A task gets easier with company."
    model.add_user_statement("pattern", confirmed)
    other = model.add_user_statement("pattern", "Sleep is interrupted.")
    assert other is not None
    if status == "deleted":
        assert model.delete_node(other)
    else:
        with sqlite3.connect(open_database_path(tmp_path)) as connection:
            connection.execute(
                "UPDATE nodes SET status = ? WHERE id = ?", (status, other)
            )
    model.add_user_statement("goal", "Sensory breaks are a goal.")
    kb = ResearchKB(tmp_path)
    kb.ingest("Task reading", "Task source", "Task initiation.")
    kb.ingest("Sleep reading", "Sleep source", "Sleep routines.")
    kb.ingest("Sensory reading", "Sensory source", "Sensory breaks.")

    _, content = _digest(model)

    assert "Task reading" in content
    assert "Sleep reading" not in content
    assert "Sensory reading" not in content
    assert embedder.queries == [confirmed]


@pytest.mark.parametrize("corpus", ["empty", "unrelated", "deleted"])
def test_no_match_preserves_the_existing_reflection_digest(
    tmp_path: Path, embedder: ConceptEmbedder, corpus: str
) -> None:
    model = UserModel(tmp_path)
    statement = _pending(model)
    model.add_user_statement("pattern", "Task initiation takes effort.")
    kb = ResearchKB(tmp_path)
    if corpus != "empty":
        doc_id = kb.ingest("Sleep reading", "Sleep source", "Sleep routines.")
        if corpus == "deleted":
            kb.delete_document(doc_id)

    state, content = _digest(model)

    assert state == "delivered"
    assert content == f"Reflection digest\n• {statement}"
    if corpus in {"empty", "deleted"}:
        assert embedder.queries == []


def test_readings_are_deduplicated_across_chunks_and_patterns_and_bounded(
    tmp_path: Path, embedder: ConceptEmbedder
) -> None:
    model = UserModel(tmp_path)
    model.add_user_statement("pattern", "Task starts benefit from company.")
    model.add_user_statement("pattern", "Task starts benefit from a checklist.")
    kb = ResearchKB(tmp_path)
    for index in range(5):
        kb.ingest(
            f"Reading {index}", f"Source {index}", f"Task {index}.\n\nTask advice."
        )

    state, content = _digest(model)

    assert state == "delivered"
    assert content.count("Suggested reading") == 1
    for index in range(3):
        assert content.count(f"Reading {index}") == 1
    assert "Reading 3" not in content
    assert "Reading 4" not in content
    assert len(embedder.queries) == 2


@pytest.mark.parametrize("boundary", ["node", "topic", "source"])
def test_readings_respect_never_initiate(
    tmp_path: Path, embedder: ConceptEmbedder, boundary: str
) -> None:
    model = UserModel(tmp_path)
    statement = _pending(model)
    model.add_user_statement(
        "pattern", "Task starts are hard.", never_initiate=boundary == "node"
    )
    if boundary == "topic":
        model.add_boundary("never_initiate", "Task")
    elif boundary == "source":
        model.add_boundary("never_initiate", "Private subject")
    ResearchKB(tmp_path).ingest(
        "Private subject", "Vetted source", "Task initiation advice."
    )

    state, content = _digest(model)

    assert state == "delivered"
    assert content == f"Reflection digest\n• {statement}"
    if boundary != "source":
        assert embedder.queries == []


def test_daily_digest_retains_its_existing_content(
    tmp_path: Path, embedder: ConceptEmbedder
) -> None:
    model = UserModel(tmp_path)
    statement = _pending(model)
    model.add_user_statement("pattern", "Task starts are hard.")
    ResearchKB(tmp_path).ingest("Reading", "Source", "Task advice.")

    state, content = _digest(model, period="2026-07-15")

    assert state == "delivered"
    assert content == f"Reflection digest\n• {statement}"
    assert embedder.queries == []


def test_no_insights_or_matching_readings_still_suppresses_digest(
    tmp_path: Path, embedder: ConceptEmbedder
) -> None:
    model = UserModel(tmp_path)
    model.add_user_statement("pattern", "Task starts are hard.")

    assert _digest(model) == ("suppressed", "")
    assert embedder.queries == []


def test_embedding_failure_does_not_prevent_the_reflection_digest(
    tmp_path: Path, embedder: ConceptEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    statement = _pending(model)
    model.add_user_statement("pattern", "Task starts are hard.")
    ResearchKB(tmp_path).ingest("Reading", "Source", "Task advice.")

    def fail_query(text: str) -> np.ndarray:
        raise RuntimeError("embedding service unavailable")

    monkeypatch.setattr(embedder, "embed_query", fail_query)

    assert _digest(model) == ("delivered", f"Reflection digest\n• {statement}")


def test_long_confirmed_patterns_fit_the_research_query_limit(
    tmp_path: Path, embedder: ConceptEmbedder
) -> None:
    model = UserModel(tmp_path)
    pattern = "Task starts are hard. " + "More context. " * 200
    model.add_user_statement("pattern", pattern)
    ResearchKB(tmp_path).ingest("Reading", "Source", "Task advice.")

    state, content = _digest(model)

    assert state == "delivered"
    assert "Suggested reading" in content
    assert embedder.queries == [pattern[:2_000]]


def test_readings_append_to_existing_pending_insights(
    tmp_path: Path, embedder: ConceptEmbedder
) -> None:
    model = UserModel(tmp_path)
    statement = _pending(model)
    model.add_user_statement("pattern", "Task starts are hard.")
    ResearchKB(tmp_path).ingest("Reading", "Source", "Task advice.")

    state, content = _digest(model)

    assert state == "delivered"
    assert content.startswith(f"Reflection digest\n• {statement}\n\nSuggested reading")
    assert "Reading" in content
    assert embedder.queries == ["Task starts are hard."]


@pytest.mark.parametrize("withdrawal", ["delete", "boundary", "edit", "private"])
def test_each_pattern_is_rechecked_before_querying(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    withdrawal: str,
) -> None:
    model = UserModel(tmp_path)
    first = "Task starts are hard."
    second = "Sleep is interrupted."
    model.add_user_statement("pattern", first)
    second_id = model.add_user_statement("pattern", second)
    assert second_id is not None
    editor = UserModel(tmp_path)
    kb = ResearchKB(tmp_path)
    kb.ingest("Task reading", "Task source", "Task advice.")
    kb.ingest("Sleep reading", "Sleep source", "Sleep advice.")
    stage = research._research_stage  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def withdraw_during_first_query(name: research.ResearchStage) -> Generator[None]:
        with stage(name):
            yield
        if name == "embed" and embedder.queries[-1:] == [first]:
            if withdrawal == "delete":
                assert editor.delete_node(second_id)
            elif withdrawal == "boundary":
                editor.add_boundary("never_initiate", "Sleep")
            elif withdrawal == "edit":
                editor.edit_node(second_id, statement="A different concern.")
            else:
                editor.edit_node(second_id, never_initiate=True)

    monkeypatch.setattr(research, "_research_stage", withdraw_during_first_query)

    state, content = _digest(model)

    assert state == "delivered"
    assert "Task reading" in content
    assert "Sleep reading" not in content
    assert embedder.queries == [first]


@pytest.mark.parametrize("withdrawal", ["delete", "boundary", "edit", "private"])
def test_pattern_authority_is_rechecked_when_saving_digest(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    withdrawal: str,
) -> None:
    model = UserModel(tmp_path)
    node_id = model.add_user_statement("pattern", "Task starts are hard.")
    assert node_id is not None
    ResearchKB(tmp_path).ingest("Task reading", "Task source", "Task advice.")
    editor = UserModel(tmp_path)
    suggest = ResearchKB.suggest_readings

    def withdraw_after_matching(
        kb: ResearchKB,
        model: UserModel,
    ) -> Sequence[SearchResult]:
        readings = suggest(kb, model)
        assert readings
        if withdrawal == "delete":
            assert editor.delete_node(node_id)
        elif withdrawal == "boundary":
            editor.add_boundary("never_initiate", "Task source")
        elif withdrawal == "edit":
            editor.edit_node(node_id, statement="A different concern.")
        else:
            editor.edit_node(node_id, never_initiate=True)
        return readings

    monkeypatch.setattr(ResearchKB, "suggest_readings", withdraw_after_matching)

    assert _digest(model) == ("suppressed", "")


@pytest.mark.parametrize("pending", [False, True])
def test_source_deleted_during_later_query_is_not_saved_in_digest(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    pending: bool,
) -> None:
    model = UserModel(tmp_path)
    statement = _pending(model) if pending else ""
    model.add_user_statement("pattern", "Task starts are hard.")
    second = "Sensory overload is hard."
    model.add_user_statement("pattern", second)
    kb = ResearchKB(tmp_path)
    doc_id = kb.ingest("Task reading", "Task source", "Task advice.")
    stage = research._research_stage  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def delete_during_second_query(name: research.ResearchStage) -> Generator[None]:
        with stage(name):
            yield
        if name == "embed" and embedder.queries[-1:] == [second]:
            assert kb.delete_document(doc_id)

    monkeypatch.setattr(research, "_research_stage", delete_during_second_query)

    state, content = _digest(model)

    assert state == ("delivered" if pending else "suppressed")
    assert content == (f"Reflection digest\n• {statement}" if pending else "")


def test_source_deleted_after_matching_is_not_saved_in_digest(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(tmp_path)
    model.add_user_statement("pattern", "Task starts are hard.")
    kb = ResearchKB(tmp_path)
    doc_id = kb.ingest("Task reading", "Task source", "Task advice.")
    suggest = ResearchKB.suggest_readings

    def delete_after_matching(
        research_kb: ResearchKB,
        model: UserModel,
    ) -> Sequence[SearchResult]:
        readings = suggest(research_kb, model)
        assert readings
        assert kb.delete_document(doc_id)
        return readings

    monkeypatch.setattr(ResearchKB, "suggest_readings", delete_after_matching)

    assert _digest(model) == ("suppressed", "")


def test_digest_write_lock_covers_validation_and_insert(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(tmp_path)
    node_id = model.add_user_statement("pattern", "Task starts are hard.")
    ResearchKB(tmp_path).ingest("Task reading", "Task source", "Task advice.")
    connect = ProactivityService._connect  # pyright: ignore[reportPrivateUsage]
    blocked_writes: list[bool] = []

    @contextmanager
    def traced_connect(service: ProactivityService) -> Generator[sqlite3.Connection]:
        with connect(service) as connection:

            def try_withdrawal(sql: str) -> None:
                if "INSERT OR IGNORE INTO digests" not in sql:
                    return
                with sqlite3.connect(service.db_path, timeout=0) as writer:
                    try:
                        writer.execute(
                            "UPDATE nodes SET never_initiate = 1 WHERE id = ?",
                            (node_id,),
                        )
                    except sqlite3.OperationalError as error:
                        blocked_writes.append("locked" in str(error))
                    else:
                        blocked_writes.append(False)

            connection.set_trace_callback(try_withdrawal)
            yield connection

    monkeypatch.setattr(ProactivityService, "_connect", traced_connect)

    state, _ = _digest(model)

    assert state == "delivered"
    assert blocked_writes == [True]


def test_blocked_top_twenty_passages_cannot_hide_an_eligible_reading(
    tmp_path: Path,
    embedder: ConceptEmbedder,
) -> None:
    model = UserModel(tmp_path)
    model.add_user_statement("pattern", "Task starts are hard.")
    model.add_boundary("never_initiate", "Blocked title")
    kb = ResearchKB(tmp_path)
    kb.ingest(
        "Blocked title",
        "Blocked source",
        "\n\n".join(f"Task advice {index}." for index in range(20)),
    )
    eligible = kb.ingest("Eligible title", "Eligible source", "Task advice.")
    assert kb.query("Task", k=20)[-1]["document_id"] != eligible

    state, content = _digest(model)

    assert state == "delivered"
    assert "Eligible title" in content
    assert "Blocked title" not in content


@pytest.mark.parametrize("withdrawal", ["delete", "boundary"])
def test_pattern_withdrawn_during_reindex_never_reaches_query_embedder(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    withdrawal: str,
) -> None:
    model = UserModel(tmp_path)
    editor = UserModel(tmp_path)
    statement = "Sleep is interrupted."
    node_id = model.add_user_statement("pattern", statement)
    assert node_id is not None
    ResearchKB(tmp_path).ingest("Sleep reading", "Sleep source", "Sleep advice.")
    embedder.metadata = EmbeddingMetadata("digest-test", "v2", 3)
    encode_documents = embedder.embed_documents
    withdrawals: list[str] = []

    def withdraw_during_reindex(texts: list[str]) -> list[np.ndarray]:
        assert embedder.queries == []
        if withdrawal == "delete":
            assert editor.delete_node(node_id)
            assert model.get_node(node_id) is None
        else:
            editor.add_boundary("never_initiate", "Sleep")
            assert model.never_initiate_topics() == ["Sleep"]
        withdrawals.append(withdrawal)
        return encode_documents(texts)

    monkeypatch.setattr(embedder, "embed_documents", withdraw_during_reindex)

    assert _digest(model) == ("suppressed", "")
    assert withdrawals == [withdrawal]
    assert embedder.queries == []


def test_pattern_authorization_and_query_embedding_share_the_write_lock(
    tmp_path: Path,
    embedder: ConceptEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(tmp_path)
    node_id = model.add_user_statement("pattern", "Task starts are hard.")
    ResearchKB(tmp_path).ingest("Task reading", "Task source", "Task advice.")
    query = embedder.embed_query
    blocked_writes: list[bool] = []

    def try_withdrawal_at_embedding(text: str) -> np.ndarray:
        with sqlite3.connect(open_database_path(tmp_path), timeout=0) as writer:
            try:
                writer.execute(
                    "UPDATE nodes SET never_initiate = 1 WHERE id = ?", (node_id,)
                )
            except sqlite3.OperationalError as error:
                blocked_writes.append("locked" in str(error))
            else:
                blocked_writes.append(False)
        return query(text)

    monkeypatch.setattr(embedder, "embed_query", try_withdrawal_at_embedding)

    state, _ = _digest(model)

    assert blocked_writes == [True]
    assert state == "delivered"
