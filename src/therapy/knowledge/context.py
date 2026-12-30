"""Bounded multilingual graph + episodic context refreshed per user turn.

The graph remains authoritative durable knowledge. Relevant session summaries
are separately labeled narrative context and never participate in graduation.
Embeddings and all owner text remain in the local SQLite/data directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast
from zoneinfo import ZoneInfo

import numpy as np

from therapy import extensions
from therapy.database import open_database_path
from therapy.knowledge.embeddings import (
    MODEL_NAME as E5_MODEL_NAME,
)
from therapy.knowledge.embeddings import (
    EmbeddingBackend,
    FastEmbedBackend,
    InferenceEmbeddingBackend,
    WorkerEmbeddingBackend,
    backend_for,
    cosine_similarity,
    recall_deadline,
    recall_priority,
    remaining_recall_deadline_s,
)
from therapy.knowledge.insight import DeliveredInsight, InsightRecord, InsightService
from therapy.knowledge.relevance import RecallCue
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.user_model import (
    GRAPH_PRECEDENCE,
    ClaimKind,
    GraphContext,
    GraphEdge,
    GraphNode,
    UserModel,
    boundary_matches,
    fold_boundary_text,
    limit_observations,
    meaningful_tokens,
    meaningful_topic_overlap,
    render_context,
    render_walk_block,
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
RECENT_MARKER = "# Other conversations with this user, newest first"
_RECENT_CLOCK_PREFIX = "It is now "
_RECENT_CLOCK_SUFFIX = (
    " for the user. Use this to place dates. "
    "Do not remark on the hour unless the user does."
)
_LINE_BREAK_RE = re.compile(r"[\r\n\v\f\x1c-\x1e\u0085\u2028\u2029]+")
_RECENT_FOOTER = (
    "Use this whenever the user refers to an earlier conversation, by order, date or subject. "
    "When the user opens a new conversation generically (for example a brief greeting) and the "
    "most recent conversation left an important open thread or resonant moment (not covered by "
    "any Limit), use your judgment: you may gently offer once to pick it back up while giving "
    "them an easy out to talk about something else today. If they open with a fresh topic or "
    "the last conversation felt complete, start from a clean slate and follow their lead. "
    "Where only a title is listed, say that is all you have and never guess what was said."
)
_ALWAYS_SUMMARISED = 2
_RECENT_LISTED = 20
_RECENT_LISTED_LOCAL = 5
_SUMMARY_CHARS = 1_500
_SEARCH_RESULTS = 5
_INDEXED_WORD = re.compile(r"\w+")
_NOTHING_FOUND = "No earlier conversation matches."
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
    #: Set when the message is too short to name its language: what the person usually uses, if known.
    follow_words: NotRequired[str | None]
    #: What the person likes to be called and their age, when they gave them.
    about_person: NotRequired[str]


def empty_turn_context() -> TurnContext:
    return {
        "note": None,
        "graph": {
            "identity": [],
            "preferences": [],
            "goals": [],
            "threads": [],
            "never_initiate": [],
            "walk_nodes": [],
            "walk_edges": [],
        },
        "episodes": [],
        "insight": None,
        "resolution": None,
        "research": "",
    }


@dataclass(slots=True, repr=False)
class RecallTrace:
    """Opt-in, in-process evaluation of selection. Never exported to telemetry."""

    outcome: str = "empty"
    nodes: tuple[int, ...] = ()
    edges: tuple[int, ...] = ()
    episodes: tuple[str, ...] = ()
    rendered_nodes: tuple[int, ...] = ()
    rendered_episodes: tuple[str, ...] = ()
    clipped: bool = False
    excluded: dict[str, int] = field(default_factory=dict[str, int])

    def selected(self, graph: GraphContext, episodes: list[EpisodicContext], note: str | None) -> None:
        nodes = [
            node for key in ("identity", "preferences", "goals", "threads", "walk_nodes")
            for node in graph[key]
        ]
        self.nodes = tuple(node["id"] for node in nodes)
        self.edges = tuple(edge["id"] for edge in graph["walk_edges"])
        self.episodes = tuple(ep["session_id"] for ep in episodes)
        rendered = (note or "").splitlines()
        self.clipped = "[Context clipped to token budget]" in rendered
        self.rendered_nodes = tuple(
            n["id"] for n in nodes
            if any(line.endswith(f"({n['status']}) {n['statement']}") for line in rendered)
        )
        self.rendered_episodes = tuple(
            ep["session_id"] for ep in episodes
            if f"- [{ep['started_at'][:10]}] {ep['summary']}" in rendered
        )
        self.outcome = "selected" if self.nodes or self.edges or self.episodes else "empty"


PROPOSED_INSIGHT_SEMANTIC_THRESHOLD = 0.80
PROPOSED_INSIGHT_SEMANTIC_MARGIN = 0.04
SEMANTIC_CONTRASTIVE_MARGIN = 0.07
#: Exclude any query-space anchor whose cosine to the live query sits at least
#: this far above the median anchor similarity (prevents anchor-topic blind spots).
_ANCHOR_TOPIC_EXCLUSION_GAP = 0.065
_LEGACY_SEMANTIC_BASELINE_ANCHORS: tuple[str, ...] = (
    "What is the capital of France?",
    "How do I calculate the area of a rectangle?",
    "What is the boiling point of water in Celsius?",
)
#: Symmetric EN/PT/ES neutral query-space anchors (3 topics x 3 languages) for
#: anisotropic models (`intfloat/multilingual-e5-small`). Embedded via query
#: prefix so query-vs-doc similarities share the exact asymmetric cone of live
#: queries, while leaving 6 off-topic anchors across all 3 languages if any
#: live query matches one of the 3 anchor topics.
_SEMANTIC_BASELINE_ANCHORS: tuple[str, ...] = (
    "What is the capital of France?",
    "How do I calculate the area of a rectangle?",
    "What is the boiling point of water in Celsius?",
    "Qual é a capital da França?",
    "Como calcular a área de um retângulo?",
    "Qual é o ponto de ebulição da água em Celsius?",
    "¿Cuál es la capital de Francia?",
    "¿Cómo calcular el área de un rectángulo?",
    "¿Cuál es el punto de ebullición del agua en Celsius?",
)

_PRODUCTION_E5_BACKENDS = (
    FastEmbedBackend,
    WorkerEmbeddingBackend,
    InferenceEmbeddingBackend,
)
_ANCHOR_CACHE_LOCK = threading.Lock()
_SHARED_E5_ANCHOR_CACHE: dict[tuple[str, str, int], tuple[np.ndarray, ...]] = {}
_INSTANCE_ANCHOR_CACHE: weakref.WeakKeyDictionary[
    object, dict[bool, tuple[np.ndarray, ...]]
] = weakref.WeakKeyDictionary()
_ANCHOR_FILL_LOCKS: dict[object, threading.Lock] = {}
_ANCHOR_FILL_FAILED_AT: dict[object, float] = {}
#: Brief per-process cooldown after a failed production anchor fill so concurrent
#: or immediately-following live turns fail open instead of piling serial RPCs.
_ANCHOR_FILL_RETRY_COOLDOWN_S = 1.0


def _is_valid_vector(vec: object, dim: int | None = None) -> bool:
    if not isinstance(vec, np.ndarray):
        return False
    arr = cast(np.ndarray[Any, Any], vec)
    if arr.ndim != 1 or arr.size == 0:
        return False
    if dim is not None and arr.size != dim:
        return False
    if not bool(np.isfinite(arr).all()):
        return False
    norm = float(np.linalg.norm(arr.astype(np.float64, copy=False)))
    return math.isfinite(norm) and norm > 0.0


def _valid_anchor_vectors(
    raw: Sequence[object], *, dim: int | None = None
) -> tuple[np.ndarray, ...]:
    valid: list[np.ndarray] = []
    expected_dim = dim
    for item in raw:
        if not _is_valid_vector(item, expected_dim):
            continue
        arr = cast(np.ndarray, item)
        if expected_dim is None:
            expected_dim = int(arr.size)
        valid.append(arr)
    return tuple(valid)


def _uses_anisotropic_embedder(embedder: EmbeddingBackend) -> bool:
    """Return True when the active embedder uses multilingual-e5-small."""
    name = getattr(getattr(embedder, "metadata", None), "name", "")
    return isinstance(name, str) and (
        name == E5_MODEL_NAME or "multilingual-e5" in name.casefold()
    )


def _production_anchor_key(embedder: EmbeddingBackend) -> tuple[str, str, int] | None:
    if not isinstance(embedder, _PRODUCTION_E5_BACKENDS):
        return None
    meta = getattr(embedder, "metadata", None)
    name = getattr(meta, "name", None)
    rev = getattr(meta, "revision", None)
    dim = getattr(meta, "dimension", None)
    if isinstance(name, str) and isinstance(rev, str) and isinstance(dim, int):
        return (name, rev, dim)
    return None


def _read_cached_anchors(
    embedder: EmbeddingBackend, *, query_space: bool
) -> tuple[np.ndarray, ...] | None:
    with _ANCHOR_CACHE_LOCK:
        if query_space and (prod_key := _production_anchor_key(embedder)) is not None:
            return _SHARED_E5_ANCHOR_CACHE.get(prod_key)
        per_instance = _INSTANCE_ANCHOR_CACHE.get(embedder)
        if per_instance is not None:
            return per_instance.get(query_space)
        return None


def _write_cached_anchors(
    embedder: EmbeddingBackend, *, query_space: bool, vectors: tuple[np.ndarray, ...]
) -> None:
    with _ANCHOR_CACHE_LOCK:
        if query_space and (prod_key := _production_anchor_key(embedder)) is not None:
            _SHARED_E5_ANCHOR_CACHE[prod_key] = vectors
            return
        per_instance = _INSTANCE_ANCHOR_CACHE.get(embedder)
        if per_instance is None:
            per_instance = {}
            _INSTANCE_ANCHOR_CACHE[embedder] = per_instance
        per_instance[query_space] = vectors


def _fill_lock_key(embedder: EmbeddingBackend, *, query_space: bool) -> object:
    prod_key = _production_anchor_key(embedder) if query_space else None
    return ("prod", prod_key) if prod_key is not None else ("inst", id(embedder), query_space)


def _fill_lock_for(lock_key: object) -> threading.Lock:
    with _ANCHOR_CACHE_LOCK:
        lock = _ANCHOR_FILL_LOCKS.get(lock_key)
        if lock is None:
            if len(_ANCHOR_FILL_LOCKS) > 512:
                _ANCHOR_FILL_LOCKS.clear()
                _ANCHOR_FILL_FAILED_AT.clear()
            lock = threading.Lock()
            _ANCHOR_FILL_LOCKS[lock_key] = lock
        return lock


def _embed_anchors(embedder: EmbeddingBackend, *, query_space: bool) -> tuple[np.ndarray, ...]:
    meta = getattr(embedder, "metadata", None)
    raw_dim = getattr(meta, "dimension", None)
    expected_dim = raw_dim if isinstance(raw_dim, int) and raw_dim > 0 else None
    if query_space:
        batch_fn = getattr(embedder, "embed_queries", None)
        if callable(batch_fn):
            raw = cast(Callable[[list[str]], Sequence[object]], batch_fn)(
                list(_SEMANTIC_BASELINE_ANCHORS)
            )
        else:
            raw = [embedder.embed_query(anchor) for anchor in _SEMANTIC_BASELINE_ANCHORS]
    else:
        raw = embedder.embed_documents(list(_LEGACY_SEMANTIC_BASELINE_ANCHORS))
    return _valid_anchor_vectors(raw, dim=expected_dim)


def _get_or_fill_anchors(
    embedder: EmbeddingBackend, *, query_space: bool
) -> tuple[np.ndarray, ...]:
    cached = _read_cached_anchors(embedder, query_space=query_space)
    if cached is not None:
        return cached
    lock_key = _fill_lock_key(embedder, query_space=query_space)
    is_prod = query_space and _production_anchor_key(embedder) is not None
    if is_prod:
        with _ANCHOR_CACHE_LOCK:
            failed_at = _ANCHOR_FILL_FAILED_AT.get(lock_key)
        if failed_at is not None and (time.monotonic() - failed_at) < _ANCHOR_FILL_RETRY_COOLDOWN_S:
            return ()
    fill_lock = _fill_lock_for(lock_key)
    rem_s = remaining_recall_deadline_s()
    if rem_s is not None:
        if rem_s <= 0.0 or not fill_lock.acquire(timeout=rem_s):
            return ()
    else:
        fill_lock.acquire()
    try:
        cached = _read_cached_anchors(embedder, query_space=query_space)
        if cached is not None:
            return cached
        if is_prod:
            with _ANCHOR_CACHE_LOCK:
                failed_at = _ANCHOR_FILL_FAILED_AT.get(lock_key)
            if (
                failed_at is not None
                and (time.monotonic() - failed_at) < _ANCHOR_FILL_RETRY_COOLDOWN_S
            ):
                return ()
        try:
            vectors = _embed_anchors(embedder, query_space=query_space)
        except Exception:
            if is_prod:
                with _ANCHOR_CACHE_LOCK:
                    _ANCHOR_FILL_FAILED_AT[lock_key] = time.monotonic()
            return ()
        if not vectors:
            if is_prod:
                with _ANCHOR_CACHE_LOCK:
                    _ANCHOR_FILL_FAILED_AT[lock_key] = time.monotonic()
            return ()
        _write_cached_anchors(embedder, query_space=query_space, vectors=vectors)
        with _ANCHOR_CACHE_LOCK:
            _ANCHOR_FILL_FAILED_AT.pop(lock_key, None)
        return vectors
    finally:
        fill_lock.release()


def warm_semantic_anchors(
    embedder: EmbeddingBackend | None = None,
    data_dir: Path | None = None,
    *,
    timeout_s: float = 2.0,
) -> tuple[np.ndarray, ...]:
    """Pre-embed and cache query-space neutral anchors outside live recall."""
    if embedder is None and os.environ.get("THERAPY_TEST_MODE") == "1":
        return ()
    target = embedder or backend_for(data_dir)
    if not _uses_anisotropic_embedder(target):
        return ()
    with recall_priority("background"), recall_deadline(timeout_s):
        return _get_or_fill_anchors(target, query_space=True)


def _require_int_in_range(value: object, low: int, high: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an int between {low} and {high}")


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """Strict per-turn memory limits."""

    max_nodes: int = 10
    max_edges: int = 10
    max_episodes: int = 3
    max_tokens: int = 1_200
    node_threshold: float = 0.46
    episode_threshold: float = 0.52
    contrastive_margin: float = SEMANTIC_CONTRASTIVE_MARGIN
    #: Room for earlier conversations. Real summaries run to about 500 characters, so
    #: this holds the last twenty. A local model rereads them on every turn, slowly.
    recent_chars: int = 12_000
    recent_chars_local: int = 1_500

    def __post_init__(self) -> None:
        if not 1 <= self.max_nodes <= 50:
            raise ValueError("max_nodes must be between 1 and 50")
        if not 0 <= self.max_edges <= 50:
            raise ValueError("max_edges must be between 0 and 50")
        if not 0 <= self.max_episodes <= 10:
            raise ValueError("max_episodes must be between 0 and 10")
        if not 100 <= self.max_tokens <= 4_000:
            raise ValueError("max_tokens must be between 100 and 4000")
        _require_int_in_range(self.recent_chars, 500, 12_000, "recent_chars")
        _require_int_in_range(self.recent_chars_local, 200, 4_000, "recent_chars_local")


def _single_line(text: str) -> str:
    """Collapse embedded line breaks so stored text cannot forge prompt structure."""
    return _LINE_BREAK_RE.sub(" ", text).strip()


def _split_prompt_lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _is_recent_clock_line(line: str) -> bool:
    return line.startswith(_RECENT_CLOCK_PREFIX) and line.endswith(_RECENT_CLOCK_SUFFIX)


def has_recent_clock_line(text: str) -> bool:
    """Whether a `RECENT_MARKER` block still carries the generated per-minute clock line."""
    lines = _split_prompt_lines(text)
    return len(lines) >= 2 and lines[0] == RECENT_MARKER and _is_recent_clock_line(lines[1])


def split_recent_conversations_block(text: str) -> tuple[str | None, str]:
    """Separate the session-stable `RECENT_MARKER` body from volatile per-turn notes and clock.

    Returns `(stable_recent, remaining)` where `stable_recent` omits the generated
    per-minute `It is now ...` clock line immediately following `RECENT_MARKER` (so it
    can sit in a cached system block without invalidating every minute) and `remaining`
    retains all other notes plus the extracted clock line. Returns `(None, text)` when
    no structurally valid `RECENT_MARKER` section exists.
    """
    lines = _split_prompt_lines(text)

    def _is_valid_header(idx: int, limit: int) -> bool:
        if lines[idx] != RECENT_MARKER:
            return False
        if idx > 0 and lines[idx - 1].strip() != "":
            return False
        if idx + 2 < limit and _is_recent_clock_line(lines[idx + 1]) and lines[idx + 2].startswith("1. "):
            return True
        return idx + 1 < limit and lines[idx + 1].startswith("1. ")

    footer_line = next((idx for idx in range(len(lines) - 1, -1, -1) if lines[idx] == _RECENT_FOOTER), -1)
    header_line = -1
    if footer_line >= 0:
        header_line = next(
            (idx for idx in range(footer_line - 1, -1, -1) if _is_valid_header(idx, footer_line)),
            -1,
        )
        end_line = footer_line + 1
    else:
        header_line = next(
            (idx for idx in range(len(lines)) if _is_valid_header(idx, len(lines))),
            -1,
        )
        end_line = next(
            (idx for idx in range(header_line + 1, len(lines)) if lines[idx].strip() == ""),
            len(lines),
        ) if header_line >= 0 else -1
    if header_line < 0:
        return None, text
    if header_line + 1 < end_line and _is_recent_clock_line(lines[header_line + 1]):
        clock_line = lines[header_line + 1]
        stable_lines = [lines[header_line], *lines[header_line + 2 : end_line]]
    else:
        clock_line = ""
        stable_lines = lines[header_line:end_line]
    stable_recent = "\n".join(stable_lines).strip()
    if not stable_recent or stable_recent == RECENT_MARKER:
        return None, text
    before = "\n".join(lines[:header_line]).strip()
    if before == MEMORY_MARKER:
        before = ""
    elif before.endswith(f"\n{MEMORY_MARKER}"):
        before = before[: -len(MEMORY_MARKER)].rstrip()
    after = "\n".join(lines[end_line:]).strip()
    remaining_parts = [part for part in (before, clock_line, after) if part]
    return stable_recent, "\n\n".join(remaining_parts)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _PastConversations:
    """Earlier conversations with everything the user has withheld or corrected applied."""

    rows: list[sqlite3.Row]
    #: Those that may be told about at all. A protected topic named once in a
    #: conversation makes its title, its summary and every other line of it suspect.
    shareable: set[str]
    cue: RecallCue
    zone: ZoneInfo
    blocked: tuple[str, ...] = ()

    def current(self, text: str, stamp: str) -> bool:
        return not self.cue.stale_statement(text, stamp) and not self.cue.contradicts(text)

    def local(self, stamp: str) -> datetime:
        started = datetime.fromisoformat(stamp)
        return (started if started.tzinfo else started.replace(tzinfo=UTC)).astimezone(self.zone)

    def when(self, stamp: str) -> str:
        return f"{self.local(stamp):%A %d %B %Y, %H:%M}"

    def heading(self, row: sqlite3.Row) -> str:
        title = _single_line(str(row["title"] or ""))
        if not title or row["id"] not in self.shareable or not self.current(title, _ended(row)):
            return self.when(row["started_at"])
        return f'{self.when(row["started_at"])} "{title[:80]}"'

    def summary(self, row: sqlite3.Row) -> str | None:
        """What may be told of it: None when withheld, empty when nothing is written yet."""
        if row["id"] not in self.shareable:
            return None
        return _single_line(" ".join(
            sentence for sentence in re.split(r"(?<=[.!?])\s+", str(row["summary"] or "").strip())
            if self.current(sentence, _ended(row))
        ))[:_SUMMARY_CHARS]


def _ended(row: sqlite3.Row) -> str:
    return str(row["ended_at"] or row["started_at"])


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
        #: Whether a local model answers, set by whoever resolves the route. Recall never does.
        self.local_model = os.environ.get("THERAPY_LLM") == "ollama" and all(
            policy.resolve_llm is None for policy in extensions.worker_policies()
        )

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
        if not items:
            return {}
        metadata = self.embedder.metadata
        result: dict[str, np.ndarray] = {}
        missing: list[tuple[str, str]] = []
        cached_rows: dict[str, sqlite3.Row] = {}
        entity_ids = [entity_id for entity_id, _ in items]
        with self._connect() as connection:
            chunk_size = 500
            for start in range(0, len(entity_ids), chunk_size):
                chunk_ids = entity_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk_ids)
                rows = connection.execute(
                    f"""
                    SELECT entity_id, vector, dimension, content_hash
                    FROM semantic_embeddings
                    WHERE entity_kind = ? AND entity_id IN ({placeholders})
                      AND model_name = ? AND model_revision = ?
                    """,
                    (kind, *chunk_ids, metadata.name, metadata.revision),
                ).fetchall()
                for row in rows:
                    cached_rows[str(row["entity_id"])] = row
        for entity_id, content in items:
            digest = _content_hash(content)
            row = cached_rows.get(entity_id)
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
                    connection.execute("BEGIN IMMEDIATE")
                    live_never_store = [
                        str(row["value"])
                        for row in connection.execute(
                            "SELECT value FROM boundaries WHERE kind = 'never_store'"
                        )
                    ]
                    for (entity_id, content), vector in zip(
                        chunk, embedded, strict=True
                    ):
                        if vector.shape != (metadata.dimension,):
                            raise RuntimeError("embedding backend dimension mismatch")
                        normalized = vector.astype(np.float32, copy=False)
                        if any(
                            boundary_matches(pattern, content)
                            for pattern in live_never_store
                        ):
                            continue
                        if kind == "node":
                            live = connection.execute(
                                "SELECT statement FROM nodes WHERE id = ?",
                                (int(entity_id),),
                            ).fetchone()
                            if live is None or str(live["statement"]) != content:
                                continue
                        elif kind == "episode":
                            live = connection.execute(
                                "SELECT summary FROM sessions WHERE id = ?",
                                (entity_id,),
                            ).fetchone()
                            if live is None or str(live["summary"] or "") != content:
                                continue
                        elif kind == "turn_chunk":
                            chunk_sid = entity_id.split(":", 1)[0]
                            live = connection.execute(
                                "SELECT 1 FROM sessions WHERE id = ?",
                                (chunk_sid,),
                            ).fetchone()
                            if live is None:
                                continue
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
    def _record_filtered(source: str, reason: str, count: int, trace: RecallTrace | None = None) -> None:
        """Record aggregate context exclusions without selected content."""
        if count < 1:
            return
        if trace is not None:
            trace.excluded[f"{source}.{reason}"] = count
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_context_filtered_items_total",
            count,
            {"source": source, "reason": "selection" if reason == "scope" else reason},
        )

    def assemble(
        self,
        topic: str,
        session_id: str,
        *,
        require_stored_session: bool = False,
        trace: RecallTrace | None = None,
    ) -> TurnContext:
        """Recall for one turn, always with the latest conversations beside it.

        Those are read without the embedder, so they survive a recall it fails.
        """
        if not session_id:
            raise ValueError("session_id is required")
        from therapy.database import owner_generation
        from therapy.inference.client import InferenceUnavailable
        from therapy.knowledge.insight import (
            _DEFER_INSIGHT_GENERATION,  # pyright: ignore[reportPrivateUsage]
        )

        with self._connect() as db:
            generation = _DEFER_INSIGHT_GENERATION.get() or owner_generation(db)
        try:
            context = self._recall(
                topic, session_id, require_stored_session=require_stored_session, trace=trace
            )
        except InferenceUnavailable:
            if (recent := self._recent_conversations(topic, session_id, generation)) is None:
                raise
            context = empty_turn_context()
        else:
            recent = self._recent_conversations(topic, session_id, generation)
        if recent is not None:
            context["note"] = f"{context['note'] or MEMORY_MARKER}\n\n{recent}"
        return context

    def _recall(
        self,
        topic: str,
        session_id: str,
        *,
        require_stored_session: bool,
        trace: RecallTrace | None,
    ) -> TurnContext:
        """Refresh semantic/episodic memory and adjacent insight for one turn."""
        import time as time_module

        from therapy.observability.telemetry import record_metric

        if trace is not None:
            trace.nodes = trace.edges = trace.episodes = ()
            trace.rendered_nodes = trace.rendered_episodes = ()
            trace.clipped = False
            trace.excluded.clear()
            trace.outcome = "empty"
        assemble_started = time_module.monotonic()
        outcome = "success"
        try:
            from therapy.database import owner_generation, owner_research_revision
            from therapy.knowledge.insight import (
                _DEFER_INSIGHT_GENERATION,  # pyright: ignore[reportPrivateUsage]
            )
            from therapy.knowledge.user_model import owner_memory_revision

            with self._connect() as connection:
                start_gen = owner_generation(connection)
                start_rev = owner_memory_revision(connection)
                # Read at most one recent tail by rowid, even in an assistant-only
                # history. An update can suppress older evidence, never add a claim.
                recent_turns = self._recent_user_turns(connection)
                pre_research_rev = owner_research_revision(connection)
                purge_row = connection.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM privacy_purge_events"
                ).fetchone()
                start_purge_id = int(purge_row[0]) if purge_row is not None else 0
                has_research_table = (
                    connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'research_documents'"
                    ).fetchone()
                    is not None
                )
                pre_research_ids: set[int] = (
                    {
                        int(row[0])
                        for row in connection.execute(
                            "SELECT id FROM research_documents"
                        )
                    }
                    if has_research_table
                    else set()
                )
                pre_research_block_sig: tuple[int, int, int, int, str] = (
                    (
                        int(r[0]),
                        int(r[1]),
                        int(r[2]),
                        int(r[3]),
                        str(r[4]),
                    )
                    if has_research_table
                    and (
                        r := connection.execute(
                            "SELECT count(*), COALESCE(MAX(id), 0), COALESCE(SUM(id), 0), "
                            "COALESCE(SUM(length(text)), 0), COALESCE(MAX(edited_at), '') "
                            "FROM research_blocks"
                        ).fetchone()
                    )
                    is not None
                    else (0, 0, 0, 0, "")
                )
            cue = RecallCue.from_turn(topic)
            if cue.offered is not None:
                cue = cue.continue_exchange(
                    (str(row["role"]), str(row["text"]))
                    for row in reversed(self.store.session_turns(session_id))
                )
            resolution = None
            if topic.strip():
                with _context_stage("insight"):
                    resolution = self.insights.resolve_conversational(
                        session_id,
                        topic,
                        require_stored_assistant=require_stored_session,
                    )
            if (
                not (cue.terms or cue.previous_session or cue.personal_overview)
                and cue.offered is None and resolution is None
            ):
                never_store_open = self.model.never_store_topics()
                with _context_stage("graph"):
                    graph = self.model.assemble_context(
                        "",
                        max_nodes=self.budget.max_nodes,
                        max_edges=self.budget.max_edges,
                    )
                latest_never_store_open = self.model.never_store_topics()
                latest_never_initiate_open = self.model.never_initiate_topics()
                cue = cue.with_recent_updates(recent_turns, [*latest_never_store_open, *latest_never_initiate_open])
                with self._connect() as connection:
                    end_gen_open = owner_generation(connection)
                    end_rev_open = owner_memory_revision(connection)
                    end_purge_open_row = connection.execute(
                        "SELECT COALESCE(MAX(id), 0) FROM privacy_purge_events"
                    ).fetchone()
                    end_purge_open = (
                        int(end_purge_open_row[0])
                        if end_purge_open_row is not None
                        else 0
                    )
                    expected_gen_open = _DEFER_INSIGHT_GENERATION.get()
                    open_gen_changed = end_gen_open != start_gen or (
                        expected_gen_open is not None
                        and end_gen_open != expected_gen_open
                    )
                    open_purged = (
                        end_purge_open != start_purge_id
                        or latest_never_store_open != never_store_open
                        or end_rev_open != start_rev
                    )
                    open_current_nodes: dict[int, tuple[str, str, bool]] = {}
                    open_current_edges: dict[int, tuple[str, str]] = {}
                    if not open_gen_changed and open_purged:
                        open_current_nodes = {
                            int(row[0]): (str(row[1]), str(row[2]), bool(row[3]))
                            for row in connection.execute(
                                "SELECT id, statement, status, never_initiate FROM nodes"
                            )
                        }
                        open_current_edges = {
                            int(row[0]): (str(row[1]), str(row[2]))
                            for row in connection.execute(
                                "SELECT id, statement, status FROM edges"
                            )
                        }
                if open_gen_changed or cue.indirect:
                    empty_open_graph: GraphContext = {
                        "identity": [],
                        "preferences": [],
                        "goals": [],
                        "threads": [],
                        "never_initiate": [],
                        "walk_nodes": [],
                        "walk_edges": [],
                    }
                    graph = empty_open_graph
                elif open_purged:
                    def _open_not_blocked(text: str) -> bool:
                        return not any(
                            boundary_matches(pattern, text)
                            for pattern in latest_never_store_open
                        ) and not any(
                            boundary_matches(pattern, text)
                            for pattern in latest_never_initiate_open
                        )

                    for key in ("identity", "preferences", "goals", "threads", "walk_nodes"):
                        refreshed_nodes: list[GraphNode] = []
                        for n in graph[key]:
                            live = open_current_nodes.get(n["id"])
                            if live is None:
                                continue
                            cur_stmt, cur_status, cur_private = live
                            if cur_private or cur_status in (
                                "rejected",
                                "superseded",
                                "needs_revalidation",
                            ):
                                continue
                            if not _open_not_blocked(cur_stmt):
                                continue
                            refreshed_nodes.append(
                                {**n, "statement": cur_stmt}
                                if cur_stmt != n["statement"]
                                else n
                            )
                        graph[key] = refreshed_nodes
                    open_live_ids = {
                        node["id"]
                        for key in ("identity", "preferences", "goals", "threads", "walk_nodes")
                        for node in graph[key]
                    }
                    refreshed_edges: list[GraphEdge] = []
                    for e in graph["walk_edges"]:
                        live_e = open_current_edges.get(e["id"])
                        if live_e is None:
                            continue
                        cur_e_stmt, cur_e_status = live_e
                        if (
                            cur_e_status != "confirmed"
                            or e["src"] not in open_live_ids
                            or e["dst"] not in open_live_ids
                            or not _open_not_blocked(cur_e_stmt)
                        ):
                            continue
                        refreshed_edges.append(
                            {**e, "statement": cur_e_stmt}
                            if cur_e_stmt != e["statement"]
                            else e
                        )
                    graph["walk_edges"] = refreshed_edges
                    graph["never_initiate"] = list(latest_never_initiate_open)
                for key in ("identity", "goals", "preferences", "threads", "walk_nodes"):
                    graph[key] = [
                        node for node in graph[key] if not cue.contradicts(node["statement"])
                        and not cue.stale_statement(node["statement"], node["last_seen"])
                    ]
                from therapy.knowledge.crisis import active_account_id

                open_crisis_note = self._crisis_guidance_note(
                    topic, active_account_id(self.model.data_dir)
                )
                note = self._render(graph, [], None, crisis=open_crisis_note)
                if trace is not None:
                    trace.selected(graph, [], note)
                    if open_gen_changed:
                        trace.outcome = "revoked"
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
            never_initiate = self.model.never_initiate_topics()
            never_store = self.model.never_store_topics()
            cue = cue.with_recent_updates(recent_turns, [*never_store, *never_initiate])
            paused, excluded_sessions = self._withdrawn_sources()
            allowed_sessions = (
                self._session_scope(cue, session_id, require_stored_session=require_stored_session)
                if cue.previous_session else None
            )
            with _context_stage("embed"):
                query = self.embedder.embed_query(cue.topic)
            with _context_stage("graph"):
                graph, source_matches = self._graph_context(
                    cue,
                    query,
                    never_initiate=never_initiate,
                    never_store=never_store,
                    allowed_sessions=allowed_sessions,
                    paused=paused,
                    trace=trace,
                )
            with _context_stage("episode"):
                episodes = self._episodes(
                    cue,
                    query,
                    session_id=session_id,
                    excluded_sessions=excluded_sessions,
                    graph_matched=bool(graph["walk_nodes"] or graph["walk_edges"]),
                    represented={
                        node.get("latest_source_session_id")
                        for node in graph["walk_nodes"]
                        if node["status"] == "observation"
                    },
                    never_initiate=never_initiate,
                    never_store=never_store,
                    allowed_sessions=allowed_sessions,
                    trace=trace,
                )
            adjacent_claim_ids: set[tuple[ClaimKind, int]] = set()
            for node in graph["walk_nodes"]:
                adjacent_claim_ids.add(("node", node["id"]))
            for edge in graph["walk_edges"]:
                adjacent_claim_ids.add(("edge", edge["id"]))
            adjacent_claim_ids.update(
                self._semantic_adjacent_proposed_ids(
                    cue,
                    query,
                    never_initiate=never_initiate,
                    never_store=never_store,
                    paused=paused,
                )
            )
            with _context_stage("insight"):
                from therapy.knowledge.crisis import (
                    active_account_id,
                    reflections_on_hold,
                )

                cur_account_id = active_account_id(self.model.data_dir)
                on_crisis_hold = reflections_on_hold(
                    self.model, self.store, account_id=cur_account_id
                )
                insight = (
                    None
                    if on_crisis_hold or resolution is not None or cue.personal_overview or cue.previous_session or cue.offered is not None
                    or any(boundary_matches(subject, topic) for _, subject, _ in cue.corrections)
                    else self.insights.next_for_topic(
                        topic,
                        session_id,
                        adjacent_claim_ids=adjacent_claim_ids,
                        require_stored_session=require_stored_session,
                    )
                )
            research = ""
            try:
                with _context_stage("research"):
                    research = self.research.grounding_context(
                        topic[:2_000], query_vector=query
                    )
            except Exception:
                research = ""
            # Final privacy and generation fence against any restore or purge
            # (including a purge whose boundary was subsequently removed) mid-recall.
            latest_never_store = self.model.never_store_topics()
            latest_never_initiate = self.model.never_initiate_topics()
            with self._connect() as connection:
                end_gen = owner_generation(connection)
                end_rev = owner_memory_revision(connection)
                end_purge_row = connection.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM privacy_purge_events"
                ).fetchone()
                end_purge_id = int(end_purge_row[0]) if end_purge_row is not None else 0
                expected_gen = _DEFER_INSIGHT_GENERATION.get()
                generation_changed = end_gen != start_gen or (
                    expected_gen is not None and end_gen != expected_gen
                )
                purge_occurred = (
                    end_purge_id != start_purge_id
                    or latest_never_store != never_store
                    or end_rev != start_rev
                )
                if generation_changed:
                    if trace is not None:
                        trace.outcome = "revoked"
                    empty_graph: GraphContext = {
                        "identity": [],
                        "preferences": [],
                        "goals": [],
                        "threads": [],
                        "never_initiate": [],
                        "walk_nodes": [],
                        "walk_edges": [],
                    }
                    self._record_items("graph", 0)
                    self._record_items("edge", 0)
                    self._record_items("episode", 0)
                    self._record_items("insight", 0)
                    self._record_items("research", 0)
                    return {
                        "note": None,
                        "graph": empty_graph,
                        "episodes": [],
                        "insight": None,
                        "resolution": None,
                        "research": "",
                    }
                current_nodes: dict[int, tuple[str, str, bool]] = {}
                current_edges: dict[int, tuple[str, str]] = {}
                surviving_nodes: set[int] = set()
                surviving_edges: set[int] = set()
                surviving_episodes: set[str] = set()
                post_research_ids: set[int] = pre_research_ids
                post_research_rev: int = pre_research_rev
                post_research_block_sig: tuple[int, int, int, int, str] = (
                    pre_research_block_sig
                )
                research_purged_during_recall = False
                if purge_occurred:
                    post_research_rev = owner_research_revision(connection)
                    current_nodes = {
                        int(row[0]): (str(row[1]), str(row[2]), bool(row[3]))
                        for row in connection.execute(
                            "SELECT id, statement, status, never_initiate FROM nodes"
                        )
                    }
                    surviving_nodes = {
                        nid
                        for nid, (_s, st, _p) in current_nodes.items()
                        if st not in ("rejected", "superseded", "needs_revalidation")
                    }
                    current_edges = {
                        int(row[0]): (str(row[1]), str(row[2]))
                        for row in connection.execute(
                            "SELECT id, statement, status FROM edges"
                        )
                    }
                    surviving_edges = {
                        eid
                        for eid, (_s, st) in current_edges.items()
                        if st not in ("rejected", "superseded", "needs_revalidation")
                    }
                    surviving_episodes = {
                        str(row[0])
                        for row in connection.execute(
                            "SELECT id FROM sessions WHERE summary IS NOT NULL"
                        )
                    }
                    post_research_ids = (
                        {
                            int(row[0])
                            for row in connection.execute(
                                "SELECT id FROM research_documents WHERE corpus_state = 'active'"
                            )
                        }
                        if has_research_table
                        else set()
                    )
                    post_research_block_sig = (
                        (
                            int(r2[0]),
                            int(r2[1]),
                            int(r2[2]),
                            int(r2[3]),
                            str(r2[4]),
                        )
                        if has_research_table
                        and (
                            r2 := connection.execute(
                                "SELECT count(*), COALESCE(MAX(id), 0), COALESCE(SUM(id), 0), "
                                "COALESCE(SUM(length(text)), 0), COALESCE(MAX(edited_at), '') "
                                "FROM research_blocks"
                            ).fetchone()
                        )
                        is not None
                        else (0, 0, 0, 0, "")
                    )
                    research_purged_during_recall = (
                        connection.execute(
                            "SELECT 1 FROM privacy_purge_events "
                            "WHERE id > ? AND research_documents_removed > 0 LIMIT 1",
                            (start_purge_id,),
                        ).fetchone()
                        is not None
                    )
            if purge_occurred:
                paused, excluded_sessions = self._withdrawn_sources()
                if insight and (insight["claim_kind"], insight["claim_id"]) in paused:
                    insight = None

                def _not_blocked(text: str) -> bool:
                    return not any(
                        boundary_matches(pattern, text)
                        for pattern in latest_never_store
                    )

                def _topic_allows_boundaries(text: str) -> bool:
                    for pattern in latest_never_initiate:
                        if boundary_matches(pattern, text) and not (
                            boundary_matches(pattern, topic)
                            or meaningful_topic_overlap(topic, pattern)
                        ):
                            return False
                    return True

                for key in ("identity", "preferences", "goals", "threads", "walk_nodes"):
                    refreshed: list[GraphNode] = []
                    for n in graph[key]:
                        # A changed owner revision invalidates the earlier quote-to-claim match.
                        if n["id"] in source_matches:
                            continue
                        live = current_nodes.get(n["id"])
                        if live is None:
                            continue
                        cur_stmt, cur_status, cur_private = live
                        if cur_status == "proposed" and ("node", n["id"]) in paused:
                            continue
                        if cue.personal_overview and (cur_private or cur_status != n["status"]):
                            continue
                        if cur_status in ("rejected", "superseded", "needs_revalidation"):
                            continue
                        if not _not_blocked(cur_stmt) or not _topic_allows_boundaries(cur_stmt):
                            continue
                        if cur_private and not meaningful_topic_overlap(topic, cur_stmt):
                            continue
                        refreshed.append(
                            {**n, "statement": cur_stmt, "never_initiate": cur_private}
                            if cur_stmt != n["statement"] or cur_private != n.get("never_initiate")
                            else n
                        )
                    graph[key] = refreshed
                live_ids = {
                    node["id"]
                    for key in ("identity", "preferences", "goals", "threads", "walk_nodes")
                    for node in graph[key]
                }
                refreshed_topical_edges: list[GraphEdge] = []
                for e in graph["walk_edges"]:
                    live_e = current_edges.get(e["id"])
                    if live_e is None:
                        continue
                    cur_e_stmt, cur_e_status = live_e
                    if (
                        cur_e_status != "confirmed"
                        or e["src"] not in live_ids
                        or e["dst"] not in live_ids
                        or not _not_blocked(cur_e_stmt)
                        or not _topic_allows_boundaries(cur_e_stmt)
                    ):
                        continue
                    refreshed_topical_edges.append(
                        {**e, "statement": cur_e_stmt}
                        if cur_e_stmt != e["statement"]
                        else e
                    )
                graph["walk_edges"] = refreshed_topical_edges
                graph["never_initiate"] = list(latest_never_initiate)
                episodes = [
                    ep
                    for ep in episodes
                    if ep["session_id"] in surviving_episodes
                    and ep["session_id"] not in excluded_sessions
                    and _not_blocked(ep["summary"])
                ]
                if insight is not None:
                    from therapy.knowledge.user_model import fold_boundary_text

                    snap_check = insight.get("statement_snapshot") or insight["reflection"]
                    if insight["claim_kind"] == "node":
                        ins_live = current_nodes.get(insight["claim_id"])
                        insight_valid = (
                            ins_live is not None
                            and ins_live[1] == "proposed"
                            and _not_blocked(ins_live[0])
                            and _topic_allows_boundaries(ins_live[0])
                            and (not ins_live[2] or meaningful_topic_overlap(topic, ins_live[0]))
                            and fold_boundary_text(ins_live[0])
                            in fold_boundary_text(snap_check)
                        )
                    else:
                        ins_e_live = current_edges.get(insight["claim_id"])
                        insight_valid = (
                            ins_e_live is not None
                            and ins_e_live[1] == "proposed"
                            and _not_blocked(ins_e_live[0])
                            and _topic_allows_boundaries(ins_e_live[0])
                            and fold_boundary_text(ins_e_live[0])
                            in fold_boundary_text(snap_check)
                        )
                    if not insight_valid or not _not_blocked(insight["reflection"]):
                        insight = None
                if resolution is not None:
                    res_live = (
                        resolution["claim_id"] in surviving_nodes
                        if resolution["claim_kind"] == "node"
                        else resolution["claim_id"] in surviving_edges
                    )
                    if not res_live or not _not_blocked(
                        resolution["statement_snapshot"]
                    ):
                        resolution = None
                if research and (
                    not _not_blocked(research)
                    or not post_research_ids
                    or research_purged_during_recall
                    or post_research_rev != pre_research_rev
                    or bool(pre_research_ids - post_research_ids)
                    or post_research_block_sig != pre_research_block_sig
                ):
                    research = ""
            graph_item_ids = {
                node["id"]
                for key in ("identity", "preferences", "goals", "threads", "walk_nodes")
                for node in graph[key]
            }
            period = cue.period_instruction
            if cue.recent_count == 2 and allowed_sessions and len(episodes) == 1:
                rank = "most recent" if episodes[0]["session_id"] == next(iter(allowed_sessions)) else "second most recent"
                period += f" The single supplied summary is from the {rank} conversation."
            discussion_note = self.insights.discussion_context(session_id)
            crisis_note = self._crisis_guidance_note(topic, cur_account_id)
            note = self._render(
                graph, episodes, insight, research, resolution, followup=cue.offered is not None,
                period=period, discussion=discussion_note, crisis=crisis_note,
            )
            if trace is not None:
                trace.selected(graph, episodes, note)
                if purge_occurred and trace.outcome == "empty":
                    trace.outcome = "revoked"
            self._record_items("graph", len(graph_item_ids))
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
        except Exception as exc:
            if trace is not None:
                from therapy.inference.client import InferenceUnavailable

                trace.outcome = "error"
                if isinstance(exc, InferenceUnavailable):
                    trace.outcome = "timeout" if exc.kind == "deadline" else "unavailable"
                elif isinstance(exc, TimeoutError):
                    trace.outcome = "timeout"
            outcome = "error"
            raise
        finally:
            record_metric(
                "therapy_context_assembly_seconds",
                time_module.monotonic() - assemble_started,
                {"outcome": outcome},
            )

    def _allows_node(
        self,
        node: GraphNode,
        topic: str,
        semantic_similarity: float,
        *,
        raised: Sequence[str] | None = None,
        unraised: Sequence[str] | None = None,
        never_store: Sequence[str] | None = None,
    ) -> bool:
        statement = node["statement"]
        if never_store is not None and any(
            boundary_matches(pattern, statement) for pattern in never_store
        ):
            return False
        if raised is None or unraised is None:
            private_patterns = self.model.never_initiate_topics()
            raised = [
                pattern
                for pattern in private_patterns
                if boundary_matches(pattern, topic)
            ]
            unraised = [
                pattern
                for pattern in private_patterns
                if not boundary_matches(pattern, topic)
            ]
        if any(boundary_matches(pattern, statement) for pattern in unraised):
            return False
        if not node["never_initiate"]:
            return True
        if any(boundary_matches(pattern, statement) for pattern in raised):
            return True
        if raised:
            return semantic_similarity >= max(0.85, self.budget.node_threshold)
        return meaningful_topic_overlap(topic, node["statement"])

    @staticmethod
    def _status_rank(status: str) -> int:
        if status == "confirmed":
            return 3
        if status == "proposed":
            return 2
        if status == "observation":
            return 1
        return 0

    @classmethod
    def _standing_rank(cls, node: GraphNode) -> tuple[int, int, str, int]:
        return (
            cls._status_rank(node["status"]),
            1 if node["user_edited"] else 0,
            str(node["last_seen"] or ""),
            int(node["id"]),
        )

    def _source_matches(
        self, cue: RecallCue, candidates: Iterable[GraphNode], boundaries: Sequence[str],
        allowed_sessions: dict[str, str] | None = None,
    ) -> set[int]:
        """Use the owner's words to match a translated claim, never as prompt text."""
        if not cue.invites_source_recall and not (allowed_sessions and cue.terms):
            return set()
        ids = [
            node["id"] for node in candidates
            if node["status"] in {"confirmed", "observation"} and not node["never_initiate"]
            and not node["user_edited"] and node.get("latest_source_session_id")
            and node["type"] not in {"boundary", "thought_record"}
            and (allowed_sessions is not None or (
                node["type"] == "pattern" if cue.personal_overview else not cue.matches(node["statement"])
            ))
        ]
        matches: set[int] = set()
        if not ids:
            return matches
        with self._connect() as connection:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                for node_id, quote, source in connection.execute(
                    f"""SELECT e.claim_id, e.quote_text, e.source_session_id FROM claim_evidence e
                        JOIN turns t ON t.id=e.source_turn_id AND t.session_id=e.source_session_id
                        WHERE e.claim_kind='node' AND e.claim_id IN ({placeholders})
                        AND e.source_state='active' AND t.role='user' AND e.quote_text!=''
                        AND instr(t.text,e.quote_text)>0""", chunk,
                ):
                    if allowed_sessions is not None and source not in allowed_sessions:
                        continue
                    if any(boundary_matches(pattern, quote) for pattern in boundaries):
                        continue
                    if cue.personal_overview or cue.matches_source(quote):
                        matches.add(node_id)
        return matches

    def _session_scope(
        self, cue: RecallCue, session_id: str, *, require_stored_session: bool,
    ) -> dict[str, str]:
        # Anchor first. Missing and blocked summaries still occupy their place.
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, started_at FROM sessions
                   WHERE ? = 1 OR id = ? OR resume_eligible = 1 OR ended_at IS NOT NULL
                   ORDER BY started_at DESC, rowid DESC""", (cue.recent_count, session_id),
            ).fetchall()
            position = next((i for i, row in enumerate(rows) if row[0] == session_id), None)
            if position is None:
                # Live voice can ask before the first turn materializes its session.
                if require_stored_session or cue.before_last or cue.offered is not None:
                    return {}
                if db.execute("SELECT 1 FROM session_deletions WHERE id = ?", (session_id,)).fetchone():
                    return {}
            prior = rows[position + 1:] if position is not None else rows
            if cue.calendar:
                zone = ZoneInfo(db.execute(
                    "SELECT timezone FROM proactivity_settings WHERE channel = 'check_in'"
                ).fetchone()[0])
                start, end = cue.date_range(datetime.now(zone).date())
                dated: dict[str, str] = {}
                for sid, stamp in prior:
                    instant = datetime.fromisoformat(stamp)
                    if instant.tzinfo is None:
                        instant = instant.replace(tzinfo=UTC)
                    local = instant.astimezone(zone)
                    if start <= local.date() < end:
                        dated[sid] = local.isoformat()
                return dated
        return dict(prior[1:] if cue.before_last else prior[:cue.recent_count])

    @staticmethod
    def _recent_user_turns(db: sqlite3.Connection) -> list[tuple[str, str]]:
        return db.execute(
            """SELECT ts, text FROM (
                   SELECT role, session_id, ts, text FROM turns ORDER BY id DESC LIMIT 64
               ) WHERE role='user' AND length(text) <= 160
                 AND session_id NOT IN (SELECT id FROM session_deletions)"""
        ).fetchall()

    def _past_conversations(
        self, topic: str, session_id: str, generation: str, *, limit: int
    ) -> _PastConversations | None:
        """What may be told of this user's other conversations, newest first."""
        from therapy.database import owner_generation

        hidden = [
            str(boundary["value"]) for boundary in self.model.boundaries()
            if boundary["kind"] == "never_store"
            or not boundary_matches(str(boundary["value"]), topic)
        ]
        _, withdrawn = self._withdrawn_sources()
        with self._connect() as db:
            if owner_generation(db) != generation or db.execute(
                "SELECT 1 FROM session_deletions WHERE id = ?", (session_id,)
            ).fetchone():
                return None
            rows = db.execute(
                """SELECT id, started_at, ended_at, title, summary FROM sessions AS s
                   WHERE id != :sid
                     AND id NOT IN (SELECT id FROM session_deletions)
                     AND EXISTS (SELECT 1 FROM turns WHERE session_id = s.id AND role = 'user')
                   ORDER BY started_at DESC, rowid DESC LIMIT :limit""",
                {"sid": session_id, "limit": limit},
            ).fetchall()
            shareable = {
                str(row["id"]) for row in rows if row["id"] not in withdrawn
                and not any(
                    boundary_matches(pattern, f"{row['title'] or ''}\n{row['summary'] or ''}")
                    for pattern in hidden
                )
            }
            for pattern in hidden:
                shareable -= self._conversations_naming(db, pattern, shareable)
            return _PastConversations(
                rows=rows,
                shareable=shareable,
                cue=RecallCue.from_turn(topic).with_recent_updates(
                    self._recent_user_turns(db), hidden
                ),
                zone=ZoneInfo(db.execute(
                    "SELECT timezone FROM proactivity_settings WHERE channel = 'check_in'"
                ).fetchone()[0]),
                blocked=tuple(hidden),
            )

    @staticmethod
    def _conversations_naming(
        db: sqlite3.Connection, pattern: str, sessions: set[str]
    ) -> set[str]:
        """Those of `sessions` with a line that names `pattern`."""
        words = _INDEXED_WORD.findall(fold_boundary_text(pattern))
        # The index only narrows down the lines to check, and it folds fewer spellings than we do.
        indexed = bool(words) and "\u00df" not in pattern and all(ord(c) < 0x250 for c in pattern)
        lines = db.execute(
            """SELECT turns.session_id, turns.text FROM turn_search
               JOIN turns ON turns.id = turn_search.rowid WHERE turn_search MATCH ?""",
            (" ".join(f'"{word}"' for word in words),),
        ) if indexed else db.execute("SELECT session_id, text FROM turns")
        return {
            str(sid) for sid, text in lines if sid in sessions and boundary_matches(pattern, text)
        }

    def _effective_recent_chars(self, *, local: bool) -> int:
        if local:
            return self.budget.recent_chars_local
        raw = os.getenv("THERAPY_RECENT_CONVERSATIONS_MAX_CHARS", "").strip()
        if raw.isascii() and raw.isdigit():
            try:
                value = int(raw)
            except ValueError:
                return self.budget.recent_chars
            return max(500, min(self.budget.recent_chars, value))
        return self.budget.recent_chars

    def _recent_conversations(
        self, topic: str, session_id: str, generation: str
    ) -> str | None:
        """The other conversations, newest first: summaries while they fit, then titles."""
        local = self.local_model
        past = self._past_conversations(
            topic, session_id, generation, limit=_RECENT_LISTED_LOCAL if local else _RECENT_LISTED
        )
        if past is None or not past.rows:
            return None
        with self._connect() as db:
            spoken = {
                row["id"]: " / ".join(
                    cleaned
                    for text, stamp in db.execute(
                        """SELECT text, ts FROM (SELECT id, text, ts FROM turns
                               WHERE session_id = ? AND role = 'user' AND text != ''
                               ORDER BY id DESC LIMIT 8) ORDER BY id""",
                        (row["id"],),
                    )
                    if past.current(text, stamp) and (cleaned := _single_line(text))
                )
                for row in past.rows[:_ALWAYS_SUMMARISED]
                if not row["summary"] and row["id"] in past.shareable
            }
        lines = [
            RECENT_MARKER,
            f"{_RECENT_CLOCK_PREFIX}{past.when(_utc_now())}{_RECENT_CLOCK_SUFFIX}",
        ]
        room = self._effective_recent_chars(local=local)
        clip = room // _ALWAYS_SUMMARISED if local else min(_SUMMARY_CHARS, room // _ALWAYS_SUMMARISED)
        for position, row in enumerate(past.rows, 1):
            head = f"{position}. {past.heading(row)}"
            summary = past.summary(row)
            said = spoken.get(row["id"], "")
            if summary is None:
                detail = ": no summary is available."
            elif summary:
                detail = f": {summary[:clip]}"
            elif said:
                detail = f": not summarised yet. The user's latest words there: {said[-clip:]}"
            else:
                detail = ""
            room -= len(head) + len(detail)
            lines.append(head + detail if position <= _ALWAYS_SUMMARISED or room >= 0 else head)
        lines.append(_RECENT_FOOTER)
        return "\n".join(lines)

    def _read_session_excerpt(
        self,
        past: _PastConversations,
        rows: Mapping[str, sqlite3.Row],
        target_sid: str,
        *,
        around_turn_id: int | None,
        query: str,
    ) -> str:
        """Return a bounded verbatim excerpt (<=12 turns, <=3500 chars) from one shareable past session."""
        if target_sid not in rows or target_sid not in past.shareable:
            return _NOTHING_FOUND
        with self._connect() as db:
            turn_rows = db.execute(
                """
                SELECT id, role, text, ts FROM turns
                WHERE session_id = ? AND role IN ('user', 'assistant') AND text != ''
                ORDER BY id ASC
                """,
                (target_sid,),
            ).fetchall()
        if not turn_rows:
            return _NOTHING_FOUND
        # Filter out any turn violating current boundaries or retracted plans.
        safe_turns = [
            row
            for row in turn_rows
            if (row["role"] != "user" or past.current(str(row["text"]), str(row["ts"])))
            and not any(boundary_matches(p, str(row["text"])) for p in past.blocked)
        ]
        if not safe_turns:
            return _NOTHING_FOUND
        window_size = 12
        center_idx: int | None = None
        if around_turn_id is not None:
            for idx, row in enumerate(safe_turns):
                if int(row["id"]) == around_turn_id:
                    center_idx = idx
                    break
        if center_idx is None and query:
            q_tokens = meaningful_tokens(query)
            best_score = 0
            for idx, row in enumerate(safe_turns):
                overlap = len(q_tokens & meaningful_tokens(str(row["text"])))
                if overlap > best_score:
                    best_score = overlap
                    center_idx = idx
        if center_idx is None:
            selected = safe_turns[-window_size:]
        else:
            half = window_size // 2
            start = max(0, center_idx - half)
            end = min(len(safe_turns), start + window_size)
            start = max(0, end - window_size)
            selected = safe_turns[start:end]
        header = f"Excerpt from {past.heading(rows[target_sid])} [session_id={target_sid}]:"
        out_lines = [header]
        budget_chars = 3_500 - len(header)
        for row in selected:
            speaker = "The user" if row["role"] == "user" else "You (companion)"
            line = f"[turn {int(row['id'])}] {speaker}: {str(row['text']).strip()[:600]}"
            if len(line) + 1 > budget_chars:
                break
            out_lines.append(line)
            budget_chars -= len(line) + 1
        return "\n".join(out_lines)

    def _chunk_search(
        self,
        past: _PastConversations,
        rows: Mapping[str, sqlite3.Row],
        query: str,
        *,
        resolve_anchors: Callable[[], tuple[np.ndarray, ...]] | None = None,
    ) -> dict[str, list[tuple[str, int, str]]]:
        """Semantic search over overlapping 4-turn (user+companion) exchange chunks."""
        from therapy.inference.client import InferenceUnavailable

        shareable_sids = sorted(past.shareable & set(rows))
        if not shareable_sids:
            return {}
        chunks: list[tuple[str, str, str, list[tuple[str, int, str]]]] = []
        with self._connect() as db:
            for sid in shareable_sids[:40]:
                trows = db.execute(
                    """
                    SELECT id, role, text, ts FROM turns
                    WHERE session_id = ? AND role IN ('user', 'assistant') AND text != ''
                    ORDER BY id ASC
                    """,
                    (sid,),
                ).fetchall()
                safe = [
                    (str(r["role"]), int(r["id"]), str(r["text"]).strip())
                    for r in trows
                    if (r["role"] != "user" or past.current(str(r["text"]), str(r["ts"])))
                    and not any(boundary_matches(p, str(r["text"])) for p in past.blocked)
                ]
                if not safe:
                    continue
                window, stride = 4, 2
                for start in range(0, len(safe), stride):
                    group = safe[start : start + window]
                    if not group:
                        break
                    chunk_id = f"{sid}:{group[0][1]}:{group[-1][1]}"
                    chunk_text = "\n".join(
                        f"{role}: {txt[:400]}" for role, _, txt in group
                    )
                    chunks.append((chunk_id, sid, chunk_text, group))
                    if start + window >= len(safe):
                        break
        if not chunks:
            return {}
        try:
            vectors = self._vectors(
                "turn_chunk", [(cid, ctext) for cid, _, ctext, _ in chunks]
            )
            target = self.embedder.embed_query(query)
        except InferenceUnavailable:
            return {}
        scored = sorted(
            (
                (cosine_similarity(target, vectors[cid]), cid, sid, group)
                for cid, sid, _, group in chunks
                if cid in vectors
            ),
            key=lambda item: -item[0],
        )
        hits: dict[str, list[tuple[str, int, str]]] = {}
        apply_contrastive = self._uses_anisotropic_embedder()
        has_candidates = bool(scored and scored[0][0] >= self.budget.episode_threshold)
        if apply_contrastive and has_candidates:
            anchor_vecs = (
                resolve_anchors()
                if resolve_anchors is not None
                else self._resolve_semantic_anchors(query_space=True)
            )
        else:
            anchor_vecs = ()
        for score, cid, sid, group in scored:
            if score < self.budget.episode_threshold:
                break
            if apply_contrastive and not self._passes_contrastive_lift(
                score,
                vectors[cid],
                query_vector=target,
                anchor_vecs=anchor_vecs,
                margin=self.budget.contrastive_margin,
                use_max=True,
            ):
                continue
            if sid in hits:
                continue
            hits[sid] = [(role, tid, txt[:300]) for role, tid, txt in group]
            if len(hits) >= 3:
                break
        return hits

    def search_conversations(
        self, arguments: Mapping[str, object], *, topic: str, session_id: str
    ) -> str:
        """Answer one `search_past_conversations` call (bidirectional search or excerpt drill-down)."""
        from therapy.database import owner_generation
        from therapy.inference.client import InferenceUnavailable

        days: list[date | None] = []
        for name in ("from_date", "to_date"):
            value = arguments.get(name)
            try:
                days.append(date.fromisoformat(str(value)) if value else None)
            except ValueError:
                return f"{name} must be a date written as YYYY-MM-DD."
        first, last = days
        dated = first is not None or last is not None
        query = str(arguments.get("query") or "").strip()[:200]
        target_sid = str(arguments.get("session_id") or "").strip()
        raw_around = arguments.get("around_turn_id")
        around_turn_id = (
            raw_around if isinstance(raw_around, int) and not isinstance(raw_around, bool) else None
        )
        words = meaningful_tokens(query)
        with self._connect() as db:
            generation = owner_generation(db)

        def candidates() -> tuple[_PastConversations, dict[str, sqlite3.Row]] | None:
            past = self._past_conversations(topic, session_id, generation, limit=1_000)
            if past is None:
                return None
            return past, {
                str(row["id"]): row for row in past.rows
                if (dated or row["id"] in past.shareable)
                and (first is None or past.local(row["started_at"]).date() >= first)
                and (last is None or past.local(row["started_at"]).date() <= last)
            }

        if (found := candidates()) is None or not found[1]:
            return _NOTHING_FOUND
        past, rows = found
        if target_sid:
            return self._read_session_excerpt(
                past, rows, target_sid, around_turn_id=around_turn_id, query=query
            )
        intro = ""
        quotes = self._matching_words(past, rows, words) if words else {}
        if query:
            ranked = list(quotes)
            ranked += [
                sid for sid, row in rows.items() if sid not in quotes
                and words & meaningful_tokens(f"{past.heading(row)} {past.summary(row) or ''}")
            ]
            if not ranked and dated:
                intro = "No conversation in that period contains those words. What there was then:"
                ranked = list(rows)
            elif not ranked:
                # Unrelated sentences also score high, so nearness alone is only a suggestion.
                intro = "No earlier conversation contains those words. The nearest ones, possibly unrelated:"
                resolved_anchors: list[tuple[np.ndarray, ...]] = []

                def _recall_anchors() -> tuple[np.ndarray, ...]:
                    if not resolved_anchors:
                        resolved_anchors.append(
                            self._resolve_semantic_anchors(query_space=True)
                        )
                    return resolved_anchors[0]

                chunk_hits = self._chunk_search(
                    past, rows, query, resolve_anchors=_recall_anchors
                )
                if chunk_hits:
                    for csid, csnips in chunk_hits.items():
                        quotes.setdefault(csid, []).extend(csnips)
                    ranked = list(chunk_hits)
                if not ranked:
                    target: np.ndarray | None = None
                    try:
                        vectors = self._vectors("episode", [
                            (sid, str(row["summary"])) for sid, row in rows.items() if past.summary(row)
                        ])
                        target = self.embedder.embed_query(query)
                        near = {sid: cosine_similarity(target, vector) for sid, vector in vectors.items()}
                    except InferenceUnavailable:
                        vectors = {}
                        near = {}
                    apply_contrastive = self._uses_anisotropic_embedder()
                    above_floor = [
                        (sid, score)
                        for sid, score in near.items()
                        if score >= self.budget.episode_threshold
                    ]
                    anchor_vecs = (
                        _recall_anchors() if apply_contrastive and above_floor else ()
                    )
                    ranked = sorted(
                        (
                            sid
                            for sid, score in above_floor
                            if not apply_contrastive
                            or self._passes_contrastive_lift(
                                score,
                                vectors[sid],
                                query_vector=target,
                                anchor_vecs=anchor_vecs,
                                margin=self.budget.contrastive_margin,
                                use_max=True,
                            )
                        ),
                        key=lambda sid: -near[sid],
                    )[:3]
                # The embedder may take a second, and the user may delete or withhold meanwhile.
                if not ranked or (found := candidates()) is None:
                    return _NOTHING_FOUND
                past, rows = found
                ranked = [
                    sid for sid in ranked
                    if sid in rows and (past.summary(rows[sid]) or sid in quotes)
                ]
                if not ranked:
                    return _NOTHING_FOUND
        else:
            ranked = list(rows)
        lines = [intro] if intro else []
        for sid in ranked[:_SEARCH_RESULTS]:
            line = f"{past.heading(rows[sid])} [session_id={sid}]: {past.summary(rows[sid]) or 'no summary is available.'}"
            if said := quotes.get(sid):
                user_parts = [f'"{text}"' for role, _, text in said if role == "user"]
                bot_parts = [f'[turn {tid}] "{text}"' for role, tid, text in said if role == "assistant"]
                if user_parts:
                    line += " The user said: " + " / ".join(user_parts)
                if bot_parts:
                    line += " You said: " + " / ".join(bot_parts)
            lines.append(line)
        if len(ranked) > _SEARCH_RESULTS:
            lines.append(
                f"{len(ranked) - _SEARCH_RESULTS} more match. Narrow the dates or the words to see them."
            )
        return "\n".join(lines)

    def _matching_words(
        self, past: _PastConversations, rows: Mapping[str, sqlite3.Row], words: set[str]
    ) -> dict[str, list[tuple[str, int, str]]]:
        """Best-matching sentences from BOTH speakers, by conversation, best conversation first."""
        quotes: dict[str, list[tuple[str, int, str]]] = {}
        with self._connect() as db:
            for sid, tid, role, text, stamp in db.execute(
                """SELECT turns.session_id, turns.id, turns.role, turns.text, turns.ts
                   FROM turn_search
                   JOIN turns ON turns.id = turn_search.rowid
                   WHERE turn_search MATCH ? AND turns.role IN ('user', 'assistant')
                     AND turns.session_id IN (SELECT value FROM json_each(?))
                   ORDER BY bm25(turn_search) LIMIT 200""",
                (
                    " OR ".join(f'"{word}"' for word in sorted(words)),
                    json.dumps(sorted(past.shareable & set(rows))),
                ),
            ):
                if len(quotes.get(sid, ())) >= 3:
                    continue
                if role == "user" and not past.current(text, stamp):
                    continue
                if any(boundary_matches(p, text) for p in past.blocked):
                    continue
                quotes.setdefault(sid, []).append((str(role), int(tid), str(text)[:300]))
        return quotes

    def _withdrawn_sources(self) -> tuple[set[tuple[str, int]], set[str]]:
        # Summaries have no sentence-level provenance. A disputed source cannot
        # override a later edit, rejection or pause via a paraphrased summary.
        with self._connect() as db:
            rows = db.execute(
                """WITH blocked(kind, id) AS (
                       SELECT claim_kind, claim_id FROM pending_insights AS p
                       WHERE (state='dismissed' OR (state='snoozed' AND snoozed_until > ?))
                       AND proposal_event_id = (SELECT max(proposal_event_id) FROM pending_insights
                           WHERE claim_kind=p.claim_kind AND claim_id=p.claim_id)
                       UNION SELECT 'node', id FROM nodes WHERE user_edited=1
                           OR status IN ('rejected','superseded','needs_revalidation')
                       UNION SELECT 'edge', id FROM edges WHERE user_edited=1
                           OR status IN ('rejected','superseded','needs_revalidation')
                   )
                   SELECT DISTINCT b.kind, b.id, e.source_session_id FROM blocked b
                   LEFT JOIN claim_evidence e ON e.claim_kind=b.kind AND e.claim_id=b.id""",
                (_utc_now(),),
            ).fetchall()
            forgotten = self.model.forgotten_sources(db)
        return (
            {(kind, claim) for kind, claim, _ in rows},
            {sid for _, _, sid in rows if sid is not None} | forgotten,
        )

    def _uses_anisotropic_embedder(self) -> bool:
        """Return True when the active embedder uses multilingual-e5-small."""
        return _uses_anisotropic_embedder(self.embedder)

    def _resolve_semantic_anchors(self, *, query_space: bool) -> tuple[np.ndarray, ...]:
        """Resolve validated neutral anchors once per recall via shared/instance cache."""
        return _get_or_fill_anchors(self.embedder, query_space=query_space)

    @staticmethod
    def _passes_contrastive_lift(
        similarity: float,
        doc_vector: np.ndarray,
        *,
        query_vector: np.ndarray | None,
        anchor_vecs: Sequence[np.ndarray],
        margin: float,
        use_max: bool,
    ) -> bool:
        """Verify `similarity - baseline(anchors, doc_vector) >= margin`.

        For anisotropic models (`use_max=True`), anchors on the live query's own
        topic (including cross-language translations) are excluded in query space
        via `(cos(q, a) - median(cos(q, anchors))) >= _ANCHOR_TOPIC_EXCLUSION_GAP`
        before taking the worst-case (`max`) off-topic anchor baseline.
        """
        if margin <= 0.0 or not anchor_vecs:
            return True
        if not _is_valid_vector(doc_vector):
            return False
        dim = int(doc_vector.size)
        valid_anchors = _valid_anchor_vectors(anchor_vecs, dim=dim)
        if not valid_anchors:
            return True
        if use_max:
            active_anchors: Sequence[np.ndarray] = valid_anchors
            if query_vector is not None and _is_valid_vector(query_vector, dim):
                q_sims = [cosine_similarity(query_vector, a) for a in valid_anchors]
                med_q = sorted(q_sims)[len(q_sims) // 2]
                off_topic = [
                    a
                    for a, qs in zip(valid_anchors, q_sims, strict=True)
                    if (qs - med_q) < _ANCHOR_TOPIC_EXCLUSION_GAP
                ]
                if not off_topic:
                    return True
                active_anchors = off_topic
            baseline = max(cosine_similarity(a, doc_vector) for a in active_anchors)
        else:
            baseline = sum(cosine_similarity(a, doc_vector) for a in valid_anchors) / len(
                valid_anchors
            )
        return (similarity - baseline) >= margin

    def _semantic_adjacent_proposed_ids(
        self,
        cue: RecallCue,
        query: np.ndarray,
        *,
        never_initiate: Sequence[str],
        never_store: Sequence[str],
        paused: set[tuple[str, int]],
    ) -> set[tuple[ClaimKind, int]]:
        """Return non-private proposed claim IDs semantically adjacent to the current turn.

        Bridges cross-lingual (EN/ES/PT) and paraphrased topical turns to queued
        proactive reflections whose canonical statement_snapshot is English, while
        strictly honoring never_store, never_initiate, paused, and constant-vector guards.
        """
        if (
            not cue.terms
            or query.size < 2
            or bool(np.allclose(query, query[0]))
        ):
            return set()
        threshold = max(PROPOSED_INSIGHT_SEMANTIC_THRESHOLD, self.budget.node_threshold)
        blocked_patterns = list(never_store)
        private_patterns = list(never_initiate)
        proposed_nodes = [
            node
            for node in self.model.nodes(include_evidence=False)
            if node["status"] == "proposed"
            and ("node", node["id"]) not in paused
            and not node["never_initiate"]
            and not any(boundary_matches(p, node["statement"]) for p in blocked_patterns)
            and not any(boundary_matches(p, node["statement"]) for p in private_patterns)
            and not cue.stale_statement(
                node["statement"], node.get("latest_source_at") or ""
            )
        ]
        matched: set[tuple[ClaimKind, int]] = set()
        if proposed_nodes:
            node_vecs = self._vectors(
                "node", [(str(node["id"]), node["statement"]) for node in proposed_nodes]
            )
            anisotropic = self._uses_anisotropic_embedder()
            anchor_vecs = self._resolve_semantic_anchors(query_space=anisotropic)
            margin = (
                max(PROPOSED_INSIGHT_SEMANTIC_MARGIN, self.budget.contrastive_margin)
                if anisotropic
                else PROPOSED_INSIGHT_SEMANTIC_MARGIN
            )
            for node in proposed_nodes:
                vec = node_vecs.get(str(node["id"]))
                if (
                    vec is None
                    or vec.size != query.size
                    or bool(np.allclose(vec, vec[0]))
                ):
                    continue
                sim = cosine_similarity(query, vec)
                if sim < threshold:
                    continue
                if not self._passes_contrastive_lift(
                    sim,
                    vec,
                    query_vector=query if anisotropic else None,
                    anchor_vecs=anchor_vecs,
                    margin=margin,
                    use_max=anisotropic,
                ):
                    continue
                matched.add(("node", node["id"]))
        return matched

    def _graph_context(
        self,
        cue: RecallCue,
        query: np.ndarray,
        *,
        never_initiate: Sequence[str] | None = None,
        never_store: Sequence[str] | None = None,
        allowed_sessions: dict[str, str] | None = None,
        paused: set[tuple[str, int]],
        trace: RecallTrace | None = None,
    ) -> tuple[GraphContext, set[int]]:
        topic = cue.topic
        private_patterns = (
            list(self.model.never_initiate_topics())
            if never_initiate is None
            else list(never_initiate)
        )
        blocked_patterns = (
            list(self.model.never_store_topics())
            if never_store is None
            else list(never_store)
        )
        raised = [
            pattern for pattern in private_patterns if boundary_matches(pattern, topic)
        ]
        unraised = [
            pattern
            for pattern in private_patterns
            if not boundary_matches(pattern, topic)
        ]

        all_nodes = self.model.nodes(include_evidence=False)
        candidates = [
            node
            for node in all_nodes
            if node["status"] not in {"rejected", "superseded", "needs_revalidation"}
            and not (node["status"] == "proposed" and ("node", node["id"]) in paused)
            and not cue.stale_statement(
                node["statement"], node["last_seen"] if node["status"] == "confirmed"
                else node.get("latest_source_at") or "",
            )
        ]
        self._record_filtered("graph", "status", len(all_nodes) - len(candidates), trace)
        if allowed_sessions is not None:
            dated = [node for node in candidates if node.get("latest_source_session_id") in allowed_sessions]
            self._record_filtered("graph", "scope", len(candidates) - len(dated), trace)
            candidates = dated
        vectors = self._vectors(
            "node", [(str(node["id"]), node["statement"]) for node in candidates]
        )
        candidates = [node for node in candidates if str(node["id"]) in vectors]
        raw_scores: dict[int, float] = {
            node["id"]: cosine_similarity(query, vectors[str(node["id"])])
            for node in candidates
        }
        status_bonus = {"confirmed": 0.04, "proposed": 0.02, "observation": 0.0}
        scored = sorted(
            (
                (
                    raw_scores[node["id"]] + status_bonus.get(node["status"], 0.0),
                    raw_scores[node["id"]],
                    node,
                )
                for node in candidates
            ),
            key=lambda item: (-item[0], -item[1], -int(item[2]["id"])),
        )
        allowed_ids = {
            node["id"]
            for _, raw_similarity, node in scored
            if self._allows_node(
                node,
                topic,
                raw_similarity,
                raised=raised,
                unraised=unraised,
                never_store=blocked_patterns,
            )
        }
        self._record_filtered("graph", "boundary", len(candidates) - len(allowed_ids), trace)
        source_matches = self._source_matches(
            cue, (node for node in candidates if node["id"] in allowed_ids),
            [*private_patterns, *blocked_patterns], allowed_sessions,
        )
        if allowed_sessions is not None:
            allowed_ids.intersection_update(source_matches)
        if cue.offered is not None:
            allowed_ids.intersection_update(
                node["id"] for node in candidates
                if node["status"] in {"confirmed", "observation"}
                and not node["never_initiate"]
                and not any(boundary_matches(p, node["statement"]) for p in private_patterns)
                and (cue.personal_overview or node["id"] in source_matches or cue.matches(node["statement"]))
                and (node["status"] == "observation" or not cue.already_offered(node["statement"]))
            )
        candidates = [node for node in candidates if node["id"] in allowed_ids]
        def standing_for(node_type: str) -> list[GraphNode]:
            if allowed_sessions is not None:
                return []
            matching = [
                node
                for node in candidates
                if node["type"] == node_type and node["status"] == "confirmed"
            ]
            matching.sort(key=self._standing_rank, reverse=True)
            return matching[:4]

        raw_buckets: dict[str, list[GraphNode]] = {
            "identity_fact": standing_for("identity_fact"),
            "preference": standing_for("preference"),
            "goal": standing_for("goal"),
            "thread": standing_for("thread"),
        }
        all_standing_ids = {
            node["id"] for bucket in raw_buckets.values() for node in bucket
        }

        def invited(node: GraphNode, score: float) -> bool:
            if cue.personal_overview:
                if node["never_initiate"] or node["status"] not in {"confirmed", "observation"}:
                    return False
                return node["id"] in source_matches or node["type"] in {
                    "identity_fact", "preference", "strength", "value", "goal",
                }
            return score >= self.budget.node_threshold and (
                node["id"] in source_matches or cue.matches(node["statement"])
            )

        ranked = [
            node
            for _, raw_score, node in scored
            if node["id"] in allowed_ids
            and node["id"] not in all_standing_ids
            and invited(node, raw_score)
        ]
        prior_ids: set[int] = set()
        rounds = cue.overview_rounds
        if cue.terms and cue.offered and not source_matches and not any(
            cue.already_offered(node["statement"]) for node in ranked
        ):
            rounds = len(cue.offered)
        if rounds:
            observations = [node for node in ranked if node["status"] == "observation"]
            page_size = min(self.budget.max_nodes, len(limit_observations(observations)))
            end = page_size * rounds
            prior_ids = {node["id"] for node in observations[:end]}
            # Once fresh candidates run out, a recognizable partial reply can
            # leave an unspoken alternative. Never recycle an entire opaque reply.
            if end - page_size < len(observations) <= end:
                for start in range(0, len(observations), page_size):
                    page = observations[start:start + page_size]
                    if any(cue.already_offered(node["statement"]) for node in page):
                        prior_ids.difference_update(node["id"] for node in page)
        relevant = limit_observations(
            node for node in ranked
            if node["id"] not in prior_ids and not cue.already_offered(node["statement"])
        )
        # Strictly enforce max_nodes across standing + semantic while reserving
        # room for topic-relevant semantic hits so standing memory never starves them.
        semantic_reserve = (
            min(len(relevant), max(1, self.budget.max_nodes // 2))
            if relevant
            else 0
        )
        standing_budget = max(0, self.budget.max_nodes - semantic_reserve)
        kept_buckets: dict[str, list[GraphNode]] = {
            key: [] for key in raw_buckets
        }
        taken_standing = 0
        # Round-robin across the 4 standing types so no single category crowds out the rest.
        for slot_idx in range(4):
            for key in ("identity_fact", "preference", "goal", "thread"):
                if taken_standing >= standing_budget:
                    break
                bucket = raw_buckets[key]
                if slot_idx < len(bucket):
                    kept_buckets[key].append(bucket[slot_idx])
                    taken_standing += 1
        identity = kept_buckets["identity_fact"]
        preferences = kept_buckets["preference"]
        goals = kept_buckets["goal"]
        threads = kept_buckets["thread"]
        standing_ids = {
            node["id"] for node in (*identity, *preferences, *goals, *threads)
        }
        remaining_for_semantic = max(0, self.budget.max_nodes - len(standing_ids))
        selected_semantic = relevant[:remaining_for_semantic]
        semantic_ids = {node["id"] for node in selected_semantic}
        selected_ids = standing_ids | semantic_ids

        def edge_allowed(edge: GraphEdge) -> bool:
            stmt = edge["statement"]
            if cue.stale_statement(stmt, edge["last_seen"]):
                return False
            if any(boundary_matches(pattern, stmt) for pattern in blocked_patterns):
                return False
            if any(boundary_matches(pattern, stmt) for pattern in unraised):
                return False
            return edge["src"] in allowed_ids and edge["dst"] in allowed_ids

        selected_edges: list[GraphEdge] = []
        if self.budget.max_edges > 0 and cue.offered is None and allowed_sessions is None:
            edges = [
                edge
                for edge in self.model.edges(status="confirmed", include_evidence=False)
                if (edge["src"] in selected_ids or edge["dst"] in selected_ids)
                and edge_allowed(edge)
                and (
                    edge["src"] in semantic_ids
                    or edge["dst"] in semantic_ids
                    or cue.matches(edge["statement"])
                )
            ]
            confirmed_by_id = {
                node["id"]: node for node in candidates if node["status"] == "confirmed"
            }
            for edge in edges:
                for endpoint in (edge["src"], edge["dst"]):
                    if endpoint in selected_ids:
                        continue
                    neighbor = confirmed_by_id.get(endpoint)
                    if neighbor is not None and len(selected_ids) < self.budget.max_nodes:
                        selected_semantic.append(neighbor)
                        selected_ids.add(endpoint)
                if edge["src"] in selected_ids and edge["dst"] in selected_ids:
                    selected_edges.append(edge)
                if len(selected_edges) >= self.budget.max_edges:
                    break
        self._record_filtered("graph", "selection", len(allowed_ids - selected_ids), trace)
        return {
            "identity": identity,
            "preferences": preferences,
            "goals": goals,
            "threads": threads,
            "never_initiate": private_patterns,
            "walk_nodes": selected_semantic,
            "walk_edges": selected_edges,
        }, source_matches

    def _episodes(
        self,
        cue: RecallCue,
        query: np.ndarray,
        *,
        session_id: str,
        excluded_sessions: set[str],
        graph_matched: bool,
        represented: set[str | None],
        never_initiate: Sequence[str] | None = None,
        never_store: Sequence[str] | None = None,
        allowed_sessions: dict[str, str] | None = None,
        trace: RecallTrace | None = None,
    ) -> list[EpisodicContext]:
        if cue.personal_overview or (cue.offered is not None and not cue.terms and not cue.previous_session):
            return []
        topic = cue.topic
        all_rows = self.store.episodic_summaries()
        if allowed_sessions is not None:
            scoped = [row for row in all_rows if row["id"] in allowed_sessions]
            self._record_filtered("episode", "scope", len(all_rows) - len(scoped), trace)
            all_rows = scoped
        if not all_rows:
            return []
        excluded = excluded_sessions | {session_id}
        current = [row for row in all_rows if row["id"] not in excluded]
        self._record_filtered("episode", "status", len(all_rows) - len(current), trace)
        all_rows = current
        boundary_patterns = (
            list(self.model.never_store_topics())
            if never_store is None
            else list(never_store)
        )
        private_topics = (
            self.model.never_initiate_topics()
            if never_initiate is None
            else list(never_initiate)
        )
        boundary_patterns.extend(
            value
            for value in private_topics
            if cue.previous_session or cue.offered is not None or not boundary_matches(value, topic)
        )
        named: set[str] = set()
        with self._connect() as db:
            for pattern in boundary_patterns:
                named |= self._conversations_naming(db, pattern, {str(row["id"]) for row in all_rows})
        rows = [
            row
            for row in all_rows
            if row["id"] not in named and not any(
                boundary_matches(pattern, str(row["summary"] or ""))
                for pattern in boundary_patterns
            )
        ]
        self._record_filtered("episode", "boundary", len(all_rows) - len(rows), trace)
        vectors = self._vectors(
            "episode", [(str(row["id"]), str(row["summary"])) for row in rows]
        )
        rows = [row for row in rows if str(row["id"]) in vectors]
        scored: list[tuple[float, RowDict]] = []
        now = datetime.now(UTC)
        for row in rows:
            similarity = cosine_similarity(query, vectors[str(row["id"])])
            started = datetime.fromisoformat(str(row["started_at"]))
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            recency = max(0.0, 1.0 - ((now - started).days / 365.0)) * 0.05
            scored.append((similarity + recency, row))
        if not cue.previous_session:
            scored.sort(key=lambda item: (-item[0], str(item[1]["started_at"])))

        if (
            self.budget.max_episodes
            and not graph_matched
            and cue.personal_invitation
            and not any(cue.matches(str(row["summary"])) for _, row in scored)
        ):
            translated = cue.translated_subject(
                [
                    str(row["summary"]) for score, row in scored
                    if score >= self.budget.episode_threshold
                ],
                self.embedder,
            )
            if translated is not None:
                cue = replace(translated, offered=cue.offered, corrections=cue.corrections)
        limit = self.budget.max_episodes
        if len(cue.terms) == 1 and cue.recent_count == 1:
            limit = min(1, limit)
        prior_slots = len(cue.offered or ()) * limit
        original = replace(cue, offered=())
        seen = 0
        episodes: list[EpisodicContext] = []
        partial: list[EpisodicContext] = []
        for score, row in scored:
            if len(episodes) >= limit:
                break
            if str(row["id"]) in represented:
                continue
            if not cue.previous_session and score < self.budget.episode_threshold:
                continue
            summary = str(row["summary"])
            recorded_at = str(row["ended_at"])
            excerpt = cue.episode_excerpt(summary, recorded_at)
            target = episodes
            if seen < prior_slots and (full := original.episode_excerpt(summary, recorded_at)):
                seen += 1
                if excerpt == full:
                    continue
                target = partial
            if excerpt:
                target.append(
                    EpisodicContext(
                        session_id=str(row["id"]),
                        started_at=(
                            allowed_sessions[str(row["id"])] if allowed_sessions is not None
                            else str(row["started_at"])
                        ),
                        summary=excerpt,
                        relevance=round(score, 4),
                    )
                )
        # Earlier follow-ups used spare slots for partial matches. The first
        # request could only have received whole excerpts.
        offset = max(0, prior_slots - max(seen, limit))
        episodes.extend(partial[offset:offset + limit - len(episodes)])
        self._record_filtered("episode", "selection", len(rows) - len(episodes), trace)
        return episodes

    @staticmethod
    def _clip_section(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        if limit <= 0:
            return ""
        clipped = text[:limit]
        boundary = clipped.rfind("\n")
        if boundary > limit // 2:
            clipped = clipped[:boundary]
        return clipped.rstrip()

    def _crisis_guidance_note(self, topic: str, account_id: str) -> str | None:
        """Surface post-crisis next-day presence and relevant learned crisis triggers carefully."""
        from therapy.knowledge.crisis import (
            build_post_crisis_context,
            latest_confirmed_crisis,
        )

        parts: list[str] = []
        latest = latest_confirmed_crisis(self.model, account_id=account_id)
        if latest is not None:
            parts.append(build_post_crisis_context(latest))
        raw_sensitive = self.model.crisis_sensitive_nodes()
        if raw_sensitive:
            blocked = [
                *self.model.never_store_topics(),
                *(p for p in self.model.never_initiate_topics() if not boundary_matches(p, topic)),
            ]
            sensitive = [
                node["statement"]
                for node in raw_sensitive
                if not any(boundary_matches(p, node["statement"]) for p in blocked)
            ][:3]
            if sensitive:
                lines = "\n".join(f"- {stmt}" for stmt in sensitive)
                parts.append(
                    "# Sensitive triggers and what helps (handle gently)\n"
                    "Use this knowledge carefully to avoid inadvertently triggering the person and to "
                    "offer paced, compassionate support when they are grounded:\n"
                    + lines
                )
        return "\n\n".join(parts) if parts else None

    def _render(
        self,
        graph: GraphContext,
        episodes: list[EpisodicContext],
        insight: DeliveredInsight | None,
        research: str = "",
        resolution: InsightRecord | None = None,
        *,
        followup: bool = False,
        period: str = "",
        discussion: str | None = None,
        crisis: str | None = None,
    ) -> str | None:
        graph_note = render_context(graph)
        episode_block = (
            "# Historical episodic narrative (context, not established truth)\n"
            "Read relative dates against the session date. Do not assume plans are "
            "still pending. The user's latest correction takes precedence.\n"
            + "\n".join(
                f"- [{episode['started_at'][:10]}] {episode['summary']}"
                for episode in episodes
            )
            if episodes
            else ""
        )
        research_block = ""
        if research:
            research_block = "# Silent technique grounding\n" + research[:1_600]
            if len(research) > 1_600:
                from therapy.observability.telemetry import record_metric

                record_metric(
                    "therapy_context_truncations_total", 1, {"source": "research"}
                )
        insight_block = (
            "# Adjacent reflection to weave naturally once\n" + insight["reflection"]
            if insight is not None
            else ""
        )
        if resolution is not None:
            if resolution.get("conversational_action") == "discuss":
                quotes = resolution.get("quotes") or []
                q_text = " | ".join(f'"{q}"' for q in quotes) if quotes else resolution["statement_snapshot"]
                resolution_block = (
                    "# Reflection discussion requested\n"
                    f"The person wants to explore the reflection you just shared ({q_text}). "
                    "Explore gently with open curiosity; never state the stored theme as a fact "
                    "about the person or pressure them to agree."
                )
            else:
                resolution_block = (
                    "# Explicit insight response recorded\n"
                    f"The owner {resolution['state']} the exact claim just raised. "
                    "Acknowledge this briefly; do not raise another insight this turn."
                )
        else:
            resolution_block = ""
        followup_block = (
            "Stay within the requested scope. Distinguish what the user explicitly stated from "
            "inferences and preserve qualifiers. Do not repeat details already shared, even "
            "rephrased or translated. If no additional detail fits, say so for this request only "
            "and ask for a clue. Do not recap an earlier topic to fill the gap."
            if followup else ""
        )
        if period:
            followup_block = period + " " + (followup_block or (
                "If nothing fits, say so for that period and ask for a clue. "
                "Do not substitute a different conversation."
            ))
        discussion_block = discussion or ""
        crisis_block = crisis or ""
        if not any(
            (graph_note, episode_block, research_block, insight_block, resolution_block, discussion_block, crisis_block, followup_block)
        ):
            return None

        ordered_sections: list[tuple[str, str]] = []
        if crisis_block:
            ordered_sections.append(("graph", crisis_block))
        if graph_note:
            ordered_sections.append(("graph", graph_note))
        if episode_block:
            ordered_sections.append(("episode", episode_block))
        if research_block:
            ordered_sections.append(("research", research_block))
        if discussion_block:
            ordered_sections.append(("insight", discussion_block))
        if insight_block:
            ordered_sections.append(("insight", insight_block))
        if resolution_block:
            ordered_sections.append(("insight", resolution_block))
        if followup_block:
            ordered_sections.append(("graph", followup_block))

        note = "\n\n".join([MEMORY_MARKER, *(body for _, body in ordered_sections)])
        max_chars = self.budget.max_tokens * 4
        if len(note) <= max_chars:
            return note

        # Priority-aware budgeting: preserve boundary/precedence guardrails, active
        # insight/resolution directives, and semantic walk nodes ahead of verbose
        # standing facts, older episodes, or optional research passages.
        from therapy.observability.telemetry import record_metric

        suffix = "\n[Context clipped to token budget]"
        budget_body = max_chars - len(MEMORY_MARKER) - len(suffix) - 2
        if budget_body <= 0:
            clipped = note[: max_chars - len(suffix)]
            return clipped + suffix

        # Build prioritized pieces:
        # 1) Mandatory turn directives (insight/resolution + never_initiate guardrail)
        # 2) Topic-relevant semantic walk_nodes + walk_edges
        # 3) Standing graph sections + episodes + research
        protected_blocks: list[tuple[str, str]] = []
        if insight_block:
            protected_blocks.append(("insight", insight_block))
        if resolution_block:
            protected_blocks.append(("insight", resolution_block))
        never_initiate_guard = (
            "Never initiate protected topics unless the current user text explicitly "
            "raises one. Application filtering has already omitted their private values."
            if graph["never_initiate"]
            else ""
        )
        if never_initiate_guard:
            protected_blocks.append(("graph", never_initiate_guard))
        if followup_block:
            protected_blocks.append(("graph", followup_block))

        walk_block = render_walk_block(graph)
        standing_only_graph: GraphContext = {
            "identity": graph["identity"],
            "preferences": graph["preferences"],
            "goals": graph["goals"],
            "threads": graph["threads"],
            "never_initiate": [],
            "walk_nodes": [],
            "walk_edges": [],
        }
        standing_block = (render_context(standing_only_graph) or "").removesuffix(
            "\n\n" + GRAPH_PRECEDENCE
        )

        optional_blocks: list[tuple[str, str]] = []
        if walk_block or standing_block:
            protected_blocks.append(("graph", GRAPH_PRECEDENCE))
            optional_blocks.extend(("graph", block) for block in (walk_block, standing_block) if block)
        if episode_block:
            optional_blocks.append(("episode", episode_block))
        if research_block:
            optional_blocks.append(("research", research_block))

        kept_protected: list[str] = []
        truncated_sources: set[str] = set()
        used = 0
        for source, block in protected_blocks:
            sep = 2 if kept_protected else 0
            remaining = budget_body - used - sep
            if remaining <= 0:
                truncated_sources.add(source)
                continue
            if len(block) <= remaining:
                kept_protected.append(block)
                used += sep + len(block)
            else:
                trimmed = self._clip_section(block, remaining)
                if trimmed:
                    kept_protected.append(trimmed)
                    used += sep + len(trimmed)
                truncated_sources.add(source)

        kept_optional: list[str] = []
        for source, block in optional_blocks:
            sep = 2 if (kept_optional or kept_protected) else 0
            remaining = budget_body - used - sep
            if remaining <= 0:
                truncated_sources.add(source)
                continue
            if len(block) <= remaining:
                kept_optional.append(block)
                used += sep + len(block)
            else:
                trimmed = self._clip_section(block, remaining)
                if trimmed:
                    kept_optional.append(trimmed)
                    used += sep + len(trimmed)
                truncated_sources.add(source)

        for source in sorted(truncated_sources):
            record_metric(
                "therapy_context_truncations_total", 1, {"source": source}
            )
        final_parts = [MEMORY_MARKER, *kept_optional, *kept_protected]
        return "\n\n".join(final_parts) + suffix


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
    "RECENT_MARKER",
    "TurnContext",
    "has_recent_clock_line",
    "replace_longitudinal_context",
    "split_recent_conversations_block",
]
