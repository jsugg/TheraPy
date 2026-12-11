"""Bounded multilingual graph + episodic context refreshed per user turn.

The graph remains authoritative durable knowledge. Relevant session summaries
are separately labeled narrative context and never participate in graduation.
Embeddings and all owner text remain in the local SQLite/data directory.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

import numpy as np

from therapy.database import open_database_path
from therapy.knowledge.embeddings import (
    EmbeddingBackend,
    backend_for,
    cosine_similarity,
)
from therapy.knowledge.insight import DeliveredInsight, InsightRecord, InsightService
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.user_model import (
    GraphContext,
    GraphEdge,
    GraphNode,
    UserModel,
    render_context,
    tokens,
)
from therapy.memory.store import MemoryStore, RowDict
from therapy.server.data_marker import confined_sqlite_path
from therapy.write_fence import FencedConnection

type ContextStage = Literal["graph", "episode", "insight", "research", "embed"]


@contextmanager
def _context_stage(stage: ContextStage) -> Generator[None, None, None]:
    """Time one bounded context-assembly stage without selected content."""
    from therapy.observability import clock
    from therapy.observability.telemetry import record_metric

    started = clock.now()
    outcome = "success"
    try:
        yield
    except Exception:
        outcome = "error"
        raise
    finally:
        # The stage's duration is the whole of this instrument, so a reading
        # the clock cannot stand behind is counted rather than published.
        elapsed = clock.measure(started)
        if elapsed is None:
            clock.record_clock_refusal()
        else:
            record_metric(
                "therapy_context_stage_seconds",
                elapsed,
                {"stage": stage, "outcome": outcome},
            )


MEMORY_MARKER = "# Longitudinal context (refreshed per turn)"
#: Missing vectors are embedded and kept this many at a time. Recall is bounded
#: for the reply it serves, and live recall is the only place they are filled
#: in, so a recall that runs out of time must keep what it finished.
_BACKFILL_CHUNK = 32


class EpisodicContext(TypedDict):
    """Retrieved narrative summary, never an established graph claim."""

    session_id: str
    started_at: str
    summary: str
    relevance: float


class TurnContext(TypedDict):
    """One bounded memory refresh result."""

    note: str | None
    graph: GraphContext
    episodes: list[EpisodicContext]
    insight: DeliveredInsight | None
    resolution: InsightRecord | None
    research: str


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """Strict per-turn memory limits."""

    max_nodes: int = 10
    max_edges: int = 10
    max_episodes: int = 3
    max_tokens: int = 1_200
    node_threshold: float = 0.46
    episode_threshold: float = 0.52

    def __post_init__(self) -> None:
        if not 1 <= self.max_nodes <= 50:
            raise ValueError("max_nodes must be between 1 and 50")
        if not 0 <= self.max_edges <= 50:
            raise ValueError("max_edges must be between 0 and 50")
        if not 0 <= self.max_episodes <= 10:
            raise ValueError("max_episodes must be between 0 and 10")
        if not 100 <= self.max_tokens <= 4_000:
            raise ValueError("max_tokens must be between 100 and 4000")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class ContextAssembler:
    """Semantic graph/episode retriever with local versioned vector cache."""

    def __init__(
        self,
        model: UserModel,
        store: MemoryStore,
        *,
        embedder: EmbeddingBackend | None = None,
        budget: ContextBudget | None = None,
        insight_service: InsightService | None = None,
        research: ResearchKB | None = None,
    ) -> None:
        self.model = model
        self.store = store
        self.embedder = embedder or backend_for(model.data_dir)
        self.budget = budget or ContextBudget()
        self.insights = insight_service or InsightService(model)
        self.research = research or ResearchKB(model.data_dir, embedder=self.embedder)
        self._db_path = open_database_path(model.data_dir)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(
            confined_sqlite_path(self._db_path), timeout=30.0, factory=FencedConnection
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    def _vectors(
        self, kind: str, items: Sequence[tuple[str, str]]
    ) -> dict[str, np.ndarray]:
        metadata = self.embedder.metadata
        result: dict[str, np.ndarray] = {}
        missing: list[tuple[str, str]] = []
        with self._connect() as connection:
            for entity_id, content in items:
                digest = _content_hash(content)
                row = connection.execute(
                    """
                    SELECT vector, dimension, content_hash
                    FROM semantic_embeddings
                    WHERE entity_kind = ? AND entity_id = ?
                      AND model_name = ? AND model_revision = ?
                    """,
                    (kind, entity_id, metadata.name, metadata.revision),
                ).fetchone()
                if (
                    row is None
                    or row["content_hash"] != digest
                    or int(row["dimension"]) != metadata.dimension
                ):
                    missing.append((entity_id, content))
                    continue
                vector = np.frombuffer(row["vector"], dtype=np.float32).copy()
                if vector.shape != (metadata.dimension,):
                    missing.append((entity_id, content))
                    continue
                result[entity_id] = vector
        for start in range(0, len(missing), _BACKFILL_CHUNK):
            chunk = missing[start : start + _BACKFILL_CHUNK]
            embedded = self.embedder.embed_documents([content for _, content in chunk])
            if len(embedded) != len(chunk):
                raise RuntimeError("embedding backend returned wrong batch length")
            with self._connect() as connection:
                with connection:
                    for (entity_id, content), vector in zip(
                        chunk, embedded, strict=True
                    ):
                        if vector.shape != (metadata.dimension,):
                            raise RuntimeError("embedding backend dimension mismatch")
                        normalized = vector.astype(np.float32, copy=False)
                        connection.execute(
                            """
                            INSERT INTO semantic_embeddings (
                                entity_kind, entity_id, model_name, model_revision,
                                dimension, content_hash, vector, indexed_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(
                                entity_kind, entity_id, model_name, model_revision
                            ) DO UPDATE SET
                                dimension = excluded.dimension,
                                content_hash = excluded.content_hash,
                                vector = excluded.vector,
                                indexed_at = excluded.indexed_at
                            """,
                            (
                                kind,
                                entity_id,
                                metadata.name,
                                metadata.revision,
                                metadata.dimension,
                                _content_hash(content),
                                normalized.tobytes(),
                                _utc_now(),
                            ),
                        )
                        result[entity_id] = normalized
        return result

    @staticmethod
    def _record_items(source: str, count: int) -> None:
        """Bounded per-source context evidence: count buckets
        only; exact selected/rendered context stays restricted."""
        from therapy.observability.model import count_bucket
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_context_items_total",
            1,
            {"source": source, "bucket": count_bucket(count)},
        )
        record_metric("therapy_context_selected_items", count, {"source": source})

    @staticmethod
    def _record_filtered(source: str, reason: str, count: int) -> None:
        """Record aggregate context exclusions without selected content."""
        if count < 1:
            return
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_context_filtered_items_total",
            count,
            {"source": source, "reason": reason},
        )

    def assemble(
        self, topic: str, session_id: str, *, require_stored_session: bool = False
    ) -> TurnContext:
        """Refresh semantic/episodic memory and adjacent insight for one turn."""
        import time as time_module

        from therapy.observability.telemetry import record_metric

        if not session_id:
            raise ValueError("session_id is required")
        assemble_started = time_module.monotonic()
        outcome = "success"
        try:
            if not topic.strip():
                with _context_stage("graph"):
                    graph = self.model.assemble_context("")
                note = self._render(graph, [], None)
                graph_count = sum(
                    len(graph[key])
                    for key in (
                        "identity",
                        "preferences",
                        "goals",
                        "threads",
                        "walk_nodes",
                    )
                )
                self._record_items("graph", graph_count)
                self._record_items("edge", len(graph["walk_edges"]))
                self._record_items("episode", 0)
                self._record_items("insight", 0)
                self._record_items("research", 0)
                if note is not None:
                    record_metric("therapy_context_rendered_chars", len(note))
                return {
                    "note": note,
                    "graph": graph,
                    "episodes": [],
                    "insight": None,
                    "resolution": None,
                    "research": "",
                }
            with _context_stage("insight"):
                resolution = self.insights.resolve_conversational(session_id, topic)
            with _context_stage("embed"):
                query = self.embedder.embed_query(topic)
            with _context_stage("graph"):
                graph = self._graph_context(topic, query)
            with _context_stage("episode"):
                episodes = self._episodes(topic, query)
            adjacent_claim_ids = {
                node["id"]
                for key in ("identity", "preferences", "goals", "threads", "walk_nodes")
                for node in graph[key]
            }
            with _context_stage("insight"):
                insight = (
                    None
                    if resolution is not None
                    else self.insights.next_for_topic(
                        topic, session_id, adjacent_claim_ids=adjacent_claim_ids,
                        require_stored_session=require_stored_session,
                    )
                )
            with _context_stage("research"):
                research = self.research.grounding_context(topic)
            note = self._render(graph, episodes, insight, research, resolution)
            self._record_items("graph", len(adjacent_claim_ids))
            self._record_items("edge", len(graph["walk_edges"]))
            self._record_items("episode", len(episodes))
            self._record_items("insight", 1 if insight else 0)
            self._record_items("research", 1 if research else 0)
            if note is not None:
                record_metric("therapy_context_rendered_chars", len(note))
            return {
                "note": note,
                "graph": graph,
                "episodes": episodes,
                "insight": insight,
                "resolution": resolution,
                "research": research,
            }
        except Exception:
            outcome = "error"
            raise
        finally:
            record_metric(
                "therapy_context_assembly_seconds",
                time_module.monotonic() - assemble_started,
                {"outcome": outcome},
            )

    def _allows_node(
        self, node: GraphNode, topic: str, semantic_similarity: float
    ) -> bool:
        lowered = topic.casefold()
        statement = node["statement"].casefold()
        private_patterns = [
            value.casefold() for value in self.model.never_initiate_topics()
        ]
        raised = [pattern for pattern in private_patterns if pattern in lowered]
        unraised = [pattern for pattern in private_patterns if pattern not in lowered]
        if any(pattern in statement for pattern in unraised):
            return False
        if not node["never_initiate"]:
            return True
        if any(pattern in statement for pattern in raised):
            return True
        if raised:
            return semantic_similarity >= max(0.85, self.budget.node_threshold)
        return bool(tokens(topic) & tokens(node["statement"]))

    def _graph_context(self, topic: str, query: np.ndarray) -> GraphContext:
        all_nodes = self.model.nodes()
        candidates = [
            node
            for node in all_nodes
            if node["status"] not in {"rejected", "superseded", "needs_revalidation"}
        ]
        self._record_filtered("graph", "status", len(all_nodes) - len(candidates))
        vectors = self._vectors(
            "node", [(str(node["id"]), node["statement"]) for node in candidates]
        )
        scored = sorted(
            (
                (cosine_similarity(query, vectors[str(node["id"])]), node)
                for node in candidates
            ),
            key=lambda item: (-item[0], item[1]["id"]),
        )
        allowed_ids = {
            node["id"]
            for similarity, node in scored
            if self._allows_node(node, topic, similarity)
        }
        self._record_filtered("graph", "boundary", len(candidates) - len(allowed_ids))
        candidates = [node for node in candidates if node["id"] in allowed_ids]
        semantic = [
            node
            for score, node in scored
            if node["id"] in allowed_ids and score >= self.budget.node_threshold
        ][: self.budget.max_nodes]
        standing_statuses = {"observation", "proposed", "confirmed"}
        identity = [
            node
            for node in candidates
            if node["type"] == "identity_fact" and node["status"] in standing_statuses
        ][:4]
        preferences = [
            node
            for node in candidates
            if node["type"] == "preference" and node["status"] in standing_statuses
        ][:4]
        goals = [
            node
            for node in candidates
            if node["type"] == "goal" and node["status"] in standing_statuses
        ][:4]
        threads = [
            node
            for node in candidates
            if node["type"] == "thread" and node["status"] in standing_statuses
        ][:4]
        selected: list[GraphNode] = []
        selected_ids: set[int] = set()
        for node in (*identity, *preferences, *goals, *threads, *semantic):
            if node["id"] not in selected_ids and len(selected) < self.budget.max_nodes:
                selected.append(node)
                selected_ids.add(node["id"])
        edges = [
            edge
            for edge in self.model.edges(status="confirmed")
            if edge["src"] in selected_ids or edge["dst"] in selected_ids
        ]
        confirmed_by_id = {
            node["id"]: node for node in candidates if node["status"] == "confirmed"
        }
        selected_edges: list[GraphEdge] = []
        for edge in edges:
            for endpoint in (edge["src"], edge["dst"]):
                if endpoint in selected_ids:
                    continue
                neighbor = confirmed_by_id.get(endpoint)
                if neighbor is not None and len(selected) < self.budget.max_nodes:
                    selected.append(neighbor)
                    selected_ids.add(endpoint)
            if edge["src"] in selected_ids and edge["dst"] in selected_ids:
                selected_edges.append(edge)
            if len(selected_edges) >= self.budget.max_edges:
                break
        standing_ids = {
            node["id"] for node in (*identity, *preferences, *goals, *threads)
        }
        self._record_filtered("graph", "selection", len(allowed_ids - selected_ids))
        return {
            "identity": identity,
            "preferences": preferences,
            "goals": goals,
            "threads": threads,
            "never_initiate": self.model.never_initiate_topics(),
            "walk_nodes": [node for node in selected if node["id"] not in standing_ids],
            "walk_edges": selected_edges,
        }

    def _episodes(self, topic: str, query: np.ndarray) -> list[EpisodicContext]:
        all_rows = self.store.episodic_summaries()
        boundary_patterns = [
            value.casefold() for value in self.model.never_store_topics()
        ]
        lowered = topic.casefold()
        boundary_patterns.extend(
            value.casefold()
            for value in self.model.never_initiate_topics()
            if value.casefold() not in lowered
        )
        rows = [
            row
            for row in all_rows
            if not any(
                pattern in str(row["summary"] or "").casefold()
                for pattern in boundary_patterns
            )
        ]
        self._record_filtered("episode", "boundary", len(all_rows) - len(rows))
        vectors = self._vectors(
            "episode", [(str(row["id"]), str(row["summary"])) for row in rows]
        )
        scored: list[tuple[float, RowDict]] = []
        now = datetime.now(UTC)
        for row in rows:
            similarity = cosine_similarity(query, vectors[str(row["id"])])
            started = datetime.fromisoformat(str(row["started_at"]))
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            recency = max(0.0, 1.0 - ((now - started).days / 365.0)) * 0.05
            scored.append((similarity + recency, row))
        scored.sort(
            key=lambda item: (-item[0], str(item[1]["started_at"])), reverse=False
        )
        episodes: list[EpisodicContext] = [
            EpisodicContext(
                session_id=str(row["id"]),
                started_at=str(row["started_at"]),
                summary=str(row["summary"]),
                relevance=round(score, 4),
            )
            for score, row in scored
            if score >= self.budget.episode_threshold
        ][: self.budget.max_episodes]
        self._record_filtered("episode", "selection", len(rows) - len(episodes))
        return episodes

    def _render(
        self,
        graph: GraphContext,
        episodes: list[EpisodicContext],
        insight: DeliveredInsight | None,
        research: str = "",
        resolution: InsightRecord | None = None,
    ) -> str | None:
        graph_note = render_context(graph)
        sections = [MEMORY_MARKER]
        if graph_note:
            sections.append(graph_note)
        if episodes:
            sections.append(
                "# Relevant episodic narrative (context, not established truth)\n"
                + "\n".join(
                    f"- [{episode['started_at'][:10]}] {episode['summary']}"
                    for episode in episodes
                )
            )
        if research:
            sections.append("# Silent technique grounding\n" + research[:1_600])
            if len(research) > 1_600:
                from therapy.observability.telemetry import record_metric

                record_metric(
                    "therapy_context_truncations_total", 1, {"source": "research"}
                )
        if insight is not None:
            sections.append(
                "# Adjacent reflection to raise once\n"
                + insight["reflection"]
                + "\nWait for an explicit answer; do not infer confirmation."
            )
        if resolution is not None:
            sections.append(
                "# Explicit insight response recorded\n"
                f"The owner {resolution['state']} the exact claim just raised. "
                "Acknowledge this briefly; do not raise another insight this turn."
            )
        if len(sections) == 1:
            return None
        note = "\n\n".join(sections)
        max_chars = self.budget.max_tokens * 4
        if len(note) <= max_chars:
            return note
        from therapy.observability.telemetry import record_metric

        for source, present in (
            ("graph", bool(graph_note)),
            ("episode", bool(episodes)),
            ("insight", insight is not None or resolution is not None),
            ("research", bool(research)),
        ):
            if present:
                record_metric(
                    "therapy_context_truncations_total", 1, {"source": source}
                )
        clipped = note[: max_chars - 40]
        boundary = clipped.rfind("\n")
        if boundary > max_chars // 2:
            clipped = clipped[:boundary]
        return clipped + "\n[Context clipped to token budget]"


def replace_longitudinal_context(
    messages: list[dict[str, Any]], note: str | None
) -> list[dict[str, Any]]:
    """Replace prior memory block while preserving system prompt and dialogue.

    The block goes behind the conversation, immediately before the newest thing
    the owner said, and its position is the whole cost of this function. A local
    model keeps what it has already read and resumes at the first word that
    differs from last time; this block is rebuilt every turn, so it is always
    that word. Ahead of the dialogue it made the model re-read the entire
    conversation before answering — a cost that grew with the conversation,
    paid out of the silence the owner sits in. Behind it, only the block and
    the newest message are ever new.

    Reading it there is no worse for the answer: what is recalled arrives
    directly in front of what it was recalled for.
    """
    filtered = [
        message
        for message in messages
        if not (
            message.get("role") == "system"
            and isinstance(message.get("content"), str)
            and str(message["content"]).startswith(MEMORY_MARKER)
        )
    ]
    if note is None:
        return filtered
    insertion = next(
        (
            index
            for index in range(len(filtered) - 1, -1, -1)
            if filtered[index].get("role") == "user"
        ),
        len(filtered),
    )
    return [
        *filtered[:insertion],
        {"role": "system", "content": note},
        *filtered[insertion:],
    ]


__all__ = [
    "ContextAssembler",
    "ContextBudget",
    "EpisodicContext",
    "MEMORY_MARKER",
    "TurnContext",
    "replace_longitudinal_context",
]
