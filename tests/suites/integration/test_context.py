"""Per-turn bounded multilingual graph + episodic context tests (Phase 4 C)."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from tests.utils.type_contracts import MetricCall, metric_recorder
from therapy.knowledge.context import (
    MEMORY_MARKER,
    ContextAssembler,
    ContextBudget,
    replace_longitudinal_context,
)
from therapy.knowledge.embeddings import EmbeddingMetadata
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore


class SemanticTestEmbedder:
    """Deterministic es/en/pt concept vectors at external model boundary."""

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata("test-multilingual", "v1", 4)

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        lowered = text.casefold()
        groups = (
            ("sleep", "sono", "dormir", "sueño"),
            ("lunch", "almoço", "almoco", "comida"),
            ("father", "pai", "padre"),
            ("portfolio", "portfólio", "portafolio", "checklist", "planning", "lista"),
        )
        vector = np.asarray(
            [
                1.0 if any(word in lowered for word in group) else 0.0
                for group in groups
            ],
            dtype=np.float32,
        )
        if not vector.any():
            vector[:] = 0.01
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


def _assembler(tmp_path: Path) -> tuple[ContextAssembler, UserModel, MemoryStore]:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(
            max_nodes=6,
            max_edges=4,
            max_episodes=2,
            max_tokens=500,
            node_threshold=0.7,
            episode_threshold=0.7,
        ),
    )
    return assembler, model, store


def test_context_budget_clipping_records_bounded_source_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.observability import telemetry

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_tokens=100, node_threshold=0.0),
    )
    model.add_user_statement("pattern", "Sleep " + "planning " * 120)
    calls: list[MetricCall] = []
    monkeypatch.setattr(
        telemetry,
        "record_metric",
        metric_recorder(calls),
    )

    result = assembler.assemble("sleep planning", "synthetic-session")

    assert result["note"] is not None
    assert result["note"].endswith("[Context clipped to token budget]")
    assert "Precedence: current explicit user statement" in result["note"]
    assert "Never diagnose from patterns." in result["note"]
    assert "Sleep planning" in result["note"]
    assert len(result["note"]) <= 400
    truncations = [
        attrs
        for name, value, attrs in calls
        if name == "therapy_context_truncations_total" and value == 1
    ]
    assert truncations == [{"source": "graph"}]
    stages = {
        attrs["stage"]
        for name, _, attrs in calls
        if name == "therapy_context_stage_seconds" and attrs["outcome"] == "success"
    }
    assert stages == {"graph", "episode", "insight", "research", "embed"}
    selected_sources = {
        attrs["source"]
        for name, _, attrs in calls
        if name == "therapy_context_selected_items"
    }
    assert selected_sources == {"graph", "edge", "episode", "insight", "research"}
    assert any(name == "therapy_context_rendered_chars" for name, _, _ in calls)
    assert "planning" not in repr(truncations)


def test_context_stage_failure_is_bounded_and_content_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.observability import telemetry

    assembler, _, _ = _assembler(tmp_path)
    calls: list[MetricCall] = []
    monkeypatch.setattr(
        telemetry,
        "record_metric",
        metric_recorder(calls),
    )

    def fail_query(_text: str) -> np.ndarray:
        raise RuntimeError("private-context-stage-canary")

    monkeypatch.setattr(assembler.embedder, "embed_query", fail_query)
    with pytest.raises(RuntimeError, match="private-context-stage"):
        assembler.assemble("private-topic-canary", "private-session-canary")

    assert any(
        name == "therapy_context_stage_seconds"
        and attrs == {"stage": "embed", "outcome": "error"}
        for name, _, attrs in calls
    )
    assert any(
        name == "therapy_context_assembly_seconds" and attrs == {"outcome": "error"}
        for name, _, attrs in calls
    )
    assert "private-" not in repr(calls)


def test_portuguese_topic_retrieves_english_graph_and_relevant_episode(
    tmp_path: Path,
) -> None:
    assembler, model, store = _assembler(tmp_path)
    lunch = model.add_user_statement("pattern", "Skips lunch when work is busy.")
    goal = model.add_user_statement("goal", "Finish the portfolio.")
    assert lunch is not None
    assert goal is not None
    relevant = store.create_session()
    store.end_session(relevant, "The user skipped lunch during a deadline.")
    irrelevant = store.create_session()
    store.end_session(irrelevant, "The user slept well after a quiet evening.")

    turn = assembler.assemble("Quero falar sobre pular o almoço.", "current")

    graph_ids = {
        node["id"] for key in ("goals", "walk_nodes") for node in turn["graph"][key]
    }
    assert lunch in graph_ids
    assert goal in graph_ids
    assert [episode["session_id"] for episode in turn["episodes"]] == [relevant]
    assert turn["note"] is not None
    assert "not established truth" in turn["note"]


def test_never_initiate_episode_is_hidden_until_user_explicitly_raises_it(
    tmp_path: Path,
) -> None:
    assembler, model, store = _assembler(tmp_path)
    model.add_boundary("never_initiate", "pai")
    model.add_boundary("never_initiate", "salary")
    private = model.add_user_statement(
        "thread", "Conflict with father.", never_initiate=True
    )
    unrelated_private = model.add_user_statement(
        "thread", "Salary negotiation remains private.", never_initiate=True
    )
    unbound_private = model.add_user_statement(
        "thread", "Medical appointment planning.", never_initiate=True
    )
    assert private is not None
    assert unrelated_private is not None
    assert unbound_private is not None
    episode = store.create_session()
    store.end_session(episode, "The user described conflict with pai and family.")
    salary_episode = store.create_session()
    store.end_session(salary_episode, "The user discussed salary negotiation.")

    unsolicited = assembler.assemble("family stress", "current")
    explicit = assembler.assemble("Quero falar do meu pai", "current")
    unbound_explicit = assembler.assemble("Medical appointment planning", "other")

    unsolicited_ids = {node["id"] for node in unsolicited["graph"]["walk_nodes"]}
    explicit_ids = {
        node["id"]
        for key in ("threads", "walk_nodes")
        for node in explicit["graph"][key]
    }
    assert private not in unsolicited_ids
    assert unsolicited["episodes"] == []
    assert private in explicit_ids
    assert explicit["episodes"][0]["session_id"] == episode
    assert unrelated_private not in explicit_ids
    assert all(item["session_id"] != salary_episode for item in explicit["episodes"])
    assert unbound_private in {
        node["id"]
        for key in ("threads", "walk_nodes")
        for node in unbound_explicit["graph"][key]
    }


def test_semantic_adjacency_delivers_insight_then_confirmation_refreshes_graph(
    tmp_path: Path,
) -> None:
    assembler, model, _store = _assembler(tmp_path)
    node_id: int | None = None
    for session_id in ("s1", "s1", "s2"):
        node_id = model.upsert_node(
            "pattern", "Skips lunch when work is busy.", session_id=session_id
        )
    assert node_id is not None
    assert model.propose(node_id)

    proposed = assembler.assemble("Tenho problemas com o almoço.", "current")
    assert proposed["insight"] is not None
    proposed_note = proposed["note"]
    assert proposed_note is not None
    assert "Skips lunch when work is busy." in proposed_note

    # Spoken/typed "Sim" does not auto-confirm; explicit button/API confirm refreshes graph.
    untouched = assembler.assemble("Sim", "current")
    assert untouched["insight"] is None
    assert untouched["resolution"] is None
    node = model.get_node(node_id)
    assert node is not None
    assert node["status"] == "proposed"
    assert assembler.insights.resolve(proposed["insight"]["insight_id"], "confirmed") is not None
    node = model.get_node(node_id)
    assert node is not None
    assert node["status"] == "confirmed"


def test_context_replacement_keeps_one_bounded_memory_block() -> None:
    messages = [
        {"role": "system", "content": "base"},
        {"role": "system", "content": MEMORY_MARKER + "\nold"},
        {"role": "user", "content": "hello"},
    ]

    refreshed = replace_longitudinal_context(messages, MEMORY_MARKER + "\nnew")
    cleared = replace_longitudinal_context(refreshed, None)

    assert [message["content"] for message in refreshed].count(
        MEMORY_MARKER + "\nnew"
    ) == 1
    assert all(
        not str(message["content"]).startswith(MEMORY_MARKER) for message in cleared
    )


def test_the_memory_block_does_not_make_the_model_reread_the_whole_conversation() -> (
    None
):
    """The point: everything after the part that changed is read again, every turn.

    A local model keeps what it has already read and picks up from the first
    word that differs from last time. The memory block is rebuilt on every
    single turn — it is the part that always differs — so sitting ahead of the
    conversation it makes the model re-read the entire conversation before it
    can start answering, and that re-reading grows with the conversation while
    the owner sits there.

    Measured on the model this ships with: 629 tokens read cold cost 14 s and
    0.35 s once kept, and 629 tokens is the smallest a conversation ever gets.
    Placed behind everything stable, only the block and the newest thing said
    are new, and the rest is free.
    """
    messages = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "the first thing I said"},
        {"role": "assistant", "content": "what it answered"},
        {"role": "user", "content": "what I just said"},
    ]

    refreshed = replace_longitudinal_context(messages, MEMORY_MARKER + "\nnote")

    block = next(
        index
        for index, message in enumerate(refreshed)
        if str(message["content"]).startswith(MEMORY_MARKER)
    )
    assert refreshed[:block] == messages[:-1], (
        "the memory block was put ahead of the conversation, so every turn of it "
        "is read again on every turn"
    )
    assert refreshed[block + 1 :] == messages[-1:], (
        "the memory block did not land next to the thing I just said"
    )


def test_per_turn_context_silently_includes_relevant_curated_technique(
    tmp_path: Path,
) -> None:
    assembler, _model, _store = _assembler(tmp_path)
    assembler.research.ingest(
        "Planning supports",
        "OT Review 2025",
        "A visible checklist can reduce planning load during task transitions.",
    )

    turn = assembler.assemble("Uma lista ajudaria no planejamento", "current")

    note = turn["note"]
    assert note is not None
    assert "visible checklist" in turn["research"]
    assert "UNTRUSTED REFERENCE MATERIAL" in turn["research"]
    assert "Silent technique grounding" in note


def test_a_recall_that_runs_out_of_time_keeps_the_vectors_it_finished(
    tmp_path: Path,
) -> None:
    """Back-fill progress survives a bounded recall.

    Live recall is the only place missing claim vectors are filled in, and it
    is bounded for the reply now. A back-fill embedded in one piece loses all of
    it whenever time runs out, so the next recall starts over and runs out again;
    in chunks, each kept as it lands, the next recall resumes. Mutation: write
    the vectors only after every chunk -> nothing kept -> RED.
    """
    from therapy.inference.client import InferenceUnavailable

    class _RunsOutAfter(SemanticTestEmbedder):
        """Embeds `budget` passages in all, then runs out of time."""

        def __init__(self, budget: int) -> None:
            self.budget = budget

        def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
            if len(texts) > self.budget:
                raise InferenceUnavailable("deadline")
            self.budget -= len(texts)
            return super().embed_documents(texts)

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for index in range(40):
        assert model.add_user_statement("pattern", f"Skips lunch on day {index}.")
    embedder = _RunsOutAfter(budget=32)
    assembler = ContextAssembler(model, store, embedder=embedder)

    with pytest.raises(InferenceUnavailable):
        assembler.assemble("lunch", "current")
    kept = _node_vectors(tmp_path)
    embedder.budget = 40
    assembler.assemble("lunch", "current")

    assert kept == 32, "the passages embedded before time ran out were thrown away"
    assert _node_vectors(tmp_path) == 40
    assert embedder.budget == 40 - 8, "the next recall embedded more than was left"


def _node_vectors(data_dir: Path) -> int:
    import sqlite3

    with sqlite3.connect(data_dir / "therapy-v2.db") as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM semantic_embeddings WHERE entity_kind = 'node'"
        ).fetchone()
    return int(row[0])


def test_standing_nodes_do_not_starve_semantic_walk_nodes_and_rank_by_status_and_recency(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    # Seed 12 standing nodes (> default max_nodes=10): older unconfirmed observations
    # first, followed by newer confirmed facts so id ASC gets the ranking backwards.
    old_obs_ids: list[int] = []
    for index in range(4):
        obs_id = model.upsert_node(
            "identity_fact", f"Older unconfirmed identity note {index}.", session_id="s1"
        )
        assert obs_id is not None
        old_obs_ids.append(obs_id)
    for index in range(4):
        assert model.add_user_statement("preference", f"Confirmed preference {index}.")
    for index in range(4):
        assert model.add_user_statement("goal", f"Confirmed goal {index}.")
    confirmed_identity = model.add_user_statement(
        "identity_fact", "Confirmed recent identity anchor."
    )
    assert confirmed_identity is not None
    lunch_pattern = model.add_user_statement(
        "pattern", "Skips lunch when work is busy."
    )
    assert lunch_pattern is not None

    assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_nodes=10, node_threshold=0.7),
    )
    turn = assembler.assemble("Quero falar sobre pular o almoço.", "current")

    walk_ids = {node["id"] for node in turn["graph"]["walk_nodes"]}
    identity_ids = {node["id"] for node in turn["graph"]["identity"]}
    assert lunch_pattern in walk_ids, "standing nodes starved topic-relevant semantic walk_nodes"
    assert confirmed_identity in identity_ids, "older observations crowded out confirmed identity"
    assert turn["note"] is not None
    assert "Skips lunch when work is busy." in turn["note"]


def test_budget_clipping_preserves_insight_resolution_and_never_initiate_notice(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    model.add_boundary("never_initiate", "salary")
    # Fill standing memory with verbose text so rendered context overflows max_tokens.
    for index in range(4):
        assert model.add_user_statement(
            "identity_fact", f"Verbose identity {index}: " + ("background " * 25)
        )
    pattern_id: int | None = None
    for session_id in ("s1", "s1", "s2"):
        pattern_id = model.upsert_node(
            "pattern", "Skips lunch when work is busy.", session_id=session_id
        )
    assert pattern_id is not None
    assert model.propose(pattern_id)

    assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_tokens=160, node_threshold=0.7),
    )
    turn1 = assembler.assemble("Quero falar sobre pular o almoço.", "budget-session")
    assert turn1["insight"] is not None
    note1 = turn1["note"]
    assert note1 is not None
    assert len(note1) <= 160 * 4
    assert "# Adjacent reflection to weave naturally once" in note1
    assert "Skips lunch when work is busy." in note1
    assert "Never initiate protected topics" in note1

    turn2 = assembler.assemble("Agora não", "budget-session")
    assert turn2["resolution"] is not None
    note2 = turn2["note"]
    assert note2 is not None
    assert len(note2) <= 160 * 4
    assert "# Explicit insight response recorded" in note2
    assert "Never initiate protected topics" in note2


def test_context_assembly_avoids_n_plus_one_and_duplicate_query_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for index in range(20):
        assert model.add_user_statement("pattern", f"Planning checklist item {index}.")
    node_a = model.add_user_statement("pattern", "Skips lunch when busy.")
    node_b = model.add_user_statement("strategy", "Keep a planning checklist.")
    assert node_a is not None
    assert node_b is not None
    assert model.upsert_edge(
        node_a, node_b, "supports", statement="A checklist helps avoid skipping lunch."
    )
    session_id = store.create_session()
    store.end_session(session_id, "Discussed planning checklist and lunch.")

    class _CountingEmbedder(SemanticTestEmbedder):
        def __init__(self) -> None:
            self.query_calls = 0

        def embed_query(self, text: str) -> np.ndarray:
            self.query_calls += 1
            return super().embed_query(text)

    embedder = _CountingEmbedder()
    assembler = ContextAssembler(model, store, embedder=embedder)
    assembler.research.ingest(
        "Planning supports",
        "OT Review 2025",
        "A visible checklist can reduce planning load during task transitions.",
    )
    # Warm cached vectors on first call so the measured steady-state turn is clean.
    assembler.assemble("planning checklist", "warm-session")

    embedder.query_calls = 0
    evidence_calls = 0
    orig_evidence = model.evidence

    def spy_evidence(*args: object, **kwargs: object) -> object:
        nonlocal evidence_calls
        evidence_calls += 1
        return orig_evidence(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(model, "evidence", spy_evidence)

    select_embedding_queries = 0
    orig_connect = assembler._connect  # pyright: ignore[reportPrivateUsage]

    class _CountingConnection(sqlite3.Connection):
        def execute(self, sql: str, parameters: object = ()) -> sqlite3.Cursor:
            nonlocal select_embedding_queries
            if "FROM semantic_embeddings" in sql:
                select_embedding_queries += 1
            return super().execute(sql, parameters)  # type: ignore[arg-type]

    from contextlib import contextmanager

    @contextmanager
    def spy_connect():
        conn = sqlite3.connect(assembler._db_path, timeout=30.0, factory=_CountingConnection)  # pyright: ignore[reportPrivateUsage]
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
        finally:
            conn.close()

    monkeypatch.setattr(assembler, "_connect", spy_connect)
    del orig_connect

    turn = assembler.assemble("Uma lista ajudaria no planejamento", "hot-session")

    assert turn["research"]
    assert embedder.query_calls == 1, f"expected 1 query embed, got {embedder.query_calls}"
    assert evidence_calls == 0, f"hot-path recall triggered {evidence_calls} N+1 evidence queries"
    assert select_embedding_queries <= 2, (
        f"expected batched semantic_embeddings SELECTs (<=2), got {select_embedding_queries}"
    )


def test_standing_slots_exclude_unconfirmed_observations_and_render_standing_edges(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    unconfirmed_obs = model.upsert_node(
        "identity_fact", "Unconfirmed speculative identity guess.", session_id="s1"
    )
    confirmed_id = model.add_user_statement(
        "identity_fact", "Lives in Porto with a dog."
    )
    lunch_pattern = model.add_user_statement(
        "pattern", "Skips lunch when work is busy."
    )
    assert unconfirmed_obs is not None
    assert confirmed_id is not None
    assert lunch_pattern is not None
    edge_id = model.add_user_edge(
        confirmed_id,
        lunch_pattern,
        "involves",
        "Busy schedule at home leads to skipped lunch.",
    )
    assert edge_id is not None

    assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_nodes=10, node_threshold=0.7),
    )
    turn = assembler.assemble("Quero falar sobre pular o almoço.", "current")

    standing_ids = {
        node["id"]
        for key in ("identity", "preferences", "goals", "threads")
        for node in turn["graph"][key]
    }
    assert unconfirmed_obs not in standing_ids, "raw observation entered standing slot"
    assert confirmed_id in standing_ids
    note = turn["note"]
    assert note is not None
    assert "Busy schedule at home leads to skipped lunch." in note, (
        "confirmed edge attached to a standing node was omitted from rendered context"
    )


def test_standing_ids_do_not_trigger_unrelated_adjacent_insights(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    goal_id: int | None = None
    for session_id in ("s1", "s1", "s2"):
        goal_id = model.upsert_node(
            "goal", "Finish the portfolio before Friday.", session_id=session_id
        )
    assert goal_id is not None
    assert model.propose(goal_id)

    assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_nodes=10, node_threshold=0.7),
    )
    unrelated_turn = assembler.assemble("I slept well last night.", "sleep-session")
    assert unrelated_turn["insight"] is None, (
        "standing goal id triggered an unrelated reflection on a sleep turn"
    )
    for turn in (unrelated_turn, assembler.assemble("", "opening")):
        assert not turn["graph"]["goals"]
        assert "Finish the portfolio" not in (turn["note"] or "")


def test_tentative_context_is_bounded_and_does_not_crowd_out_saved_memory(
    tmp_path: Path,
) -> None:
    assembler, model, _store = _assembler(tmp_path)
    saved = model.add_user_statement("strategy", "Sleep planning works for me.")
    for index in range(10):
        model.upsert_node("pattern", f"Sleep observation {index}.", session_id="s1")
    for graph in (
        assembler.assemble("sleep", "current")["graph"],
        model.assemble_context("sleep"),
    ):
        nodes = graph["walk_nodes"]
        assert sum(node["status"] == "observation" for node in nodes) == 2
        assert saved in {node["id"] for node in nodes}


def test_long_turn_over_2000_chars_and_research_errors_do_not_break_context_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assembler, model, _store = _assembler(tmp_path)
    assert model.add_user_statement("pattern", "Keep a planning checklist.")
    assembler.research.ingest(
        "Planning supports",
        "OT Review 2025",
        "A visible checklist can reduce planning load during task transitions.",
    )

    long_turn = "I want to talk about my planning checklist. " * 70
    assert len(long_turn) > 2_000
    turn = assembler.assemble(long_turn, "long-turn-session")
    assert turn["note"] is not None
    assert "visible checklist" in turn["research"]

    def explode(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("research index unavailable")

    monkeypatch.setattr(assembler.research, "grounding_context", explode)
    degraded = assembler.assemble("planning checklist", "degraded-research-session")
    assert degraded["research"] == ""
    assert degraded["note"] is not None
    assert "Keep a planning checklist." in degraded["note"]


def test_mid_embed_purge_cannot_reinsert_episode_vector_or_leak_summary(
    tmp_path: Path,
) -> None:
    """Finding #5: a never_store added while embedding cannot reinsert vector or return summary."""
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "We discussed salary.")
    store.end_session(sid, "The user worried about salary negotiations.")

    base = SemanticTestEmbedder()
    triggered = False

    class _PurgeOnEmbed(SemanticTestEmbedder):
        def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
            nonlocal triggered
            result = base.embed_documents(texts)
            if not triggered and any("salary" in t.lower() for t in texts):
                triggered = True
                model.add_boundary("never_store", "salary")
            return result

    assembler = ContextAssembler(model, store, embedder=_PurgeOnEmbed())
    assembled = assembler.assemble("negotiations", "live-session")
    assert triggered
    assert assembled["episodes"] == []
    assert "salary" not in (assembled["note"] or "").lower()
    with sqlite3.connect(tmp_path / "therapy-v2.db") as db:
        rows = db.execute(
            "SELECT entity_id FROM semantic_embeddings WHERE entity_kind = 'episode'"
        ).fetchall()
    assert rows == []


def test_unraised_boundary_blocks_edges_and_empty_topic_opening_context(
    tmp_path: Path,
) -> None:
    """Finding #10: folded whole-word boundaries filter edge statements and empty-topic opening."""
    assembler, model, _store = _assembler(tmp_path)
    model.add_boundary("never_initiate", "salary")
    model.add_boundary("never_initiate", "irmao")
    work = model.add_user_statement("thread", "Work schedule at the office.")
    stress = model.add_user_statement("pattern", "Morning tension before meetings.")
    assert work is not None
    assert stress is not None
    edge = model.add_user_edge(
        work, stress, "triggers", statement="Salary discussions trigger stress."
    )
    assert edge is not None
    brother = model.add_user_statement("identity_fact", "Meu irmão mora no Porto.")
    assert brother is not None

    lunch_ctx = assembler.assemble("work morning meetings", "lunch-session")
    assert lunch_ctx["graph"]["walk_edges"] == []
    assert "salary" not in (lunch_ctx["note"] or "").lower()

    opening = assembler.assemble("", "opening-session")
    assert all("irmão" not in n["statement"] for n in opening["graph"]["identity"])
    assert "irmão" not in (opening["note"] or "").lower()


def test_standing_edges_survive_budget_clipping_and_bounds_are_enforced(
    tmp_path: Path,
) -> None:
    """Findings #14 & #15: standing edge survives clipping, bounds hold, boundary reads are O(1)."""
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    src = model.add_user_statement("identity_fact", "Lives in Lisbon.")
    dst = model.add_user_statement("preference", "Prefers quiet mornings.")
    assert src is not None
    assert dst is not None
    rel = model.add_user_edge(
        src, dst, "supports", statement="Quiet Lisbon mornings restore energy."
    )
    assert rel is not None
    for idx in range(6):
        model.add_user_statement(
            "goal",
            f"Long standing goal number {idx} with extra descriptive detail " + ("word " * 35),
        )

    clipped_assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_tokens=250, max_nodes=8, max_edges=4, node_threshold=0.0),
    )
    clipped = clipped_assembler.assemble("quiet mornings in Lisbon", "clip-session")
    assert clipped["graph"]["walk_edges"]
    assert clipped["note"] is not None
    assert "Quiet Lisbon mornings restore energy." in clipped["note"]

    tight_assembler = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_nodes=1, max_edges=0, node_threshold=0.0),
    )
    tight = tight_assembler.assemble("Lisbon mornings", "tight-session")
    total_selected = sum(
        len(tight["graph"][k])
        for k in ("identity", "preferences", "goals", "threads", "walk_nodes")
    )
    assert total_selected <= 1
    assert tight["graph"]["walk_edges"] == []

    # Finding #15: O(1) boundary queries even with 50 confirmed nodes.
    d50 = tmp_path / "fifty"
    d50.mkdir()
    store50 = MemoryStore(d50)
    model50 = UserModel(d50)
    for i in range(50):
        model50.add_user_statement("pattern", f"Daily habit number {i} around focus.")
    assembler50 = ContextAssembler(model50, store50, embedder=SemanticTestEmbedder())
    boundary_queries = 0
    original_connect = model50._connect  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def traced_connect() -> Generator[sqlite3.Connection, None, None]:
        nonlocal boundary_queries
        with original_connect() as conn:
            def _trace(sql: str) -> None:
                nonlocal boundary_queries
                if "from boundaries" in sql.lower():
                    boundary_queries += 1

            conn.set_trace_callback(_trace)
            yield conn

    model50._connect = traced_connect  # type: ignore[method-assign]
    assembler50.assemble("focus habits", "perf-session")
    assert boundary_queries <= 7, f"Expected O(1) boundary queries, saw {boundary_queries}"
