"""Unit tests for reserved active/rejected resolution shortlists and quote-gate telemetry.

Verifies two low-risk merge-recall improvements in `therapy.knowledge.distill`:
  1. `_shortlist_targets` reserves disjoint top-K budgets for active targets
     (`RESOLUTION_ACTIVE_SHORTLIST_LIMIT = 12`) and rejected guard targets
     (`RESOLUTION_REJECTED_SHORTLIST_LIMIT = 4`), so neither bucket can crowd
     the other out of the resolver shortlist.
  2. `_resolve_candidates` emits `therapy_distillation_resolutions_total` with
     `outcome="rejected_quote_gate"` when the resolver matched a non-rejected
     target that `_quotes_support_target` blocked, instead of conflating it
     with genuine `outcome="new"` claims.

Graduation invariants (`GRADUATION_MIN_OCCURRENCES = 3`, `GRADUATION_MIN_SESSIONS = 2`)
remain strictly untouched.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from tests.fixtures.metrics import MetricCall
from therapy.inference.client import InferenceUnavailable
from therapy.knowledge.distill import (
    RESOLUTION_ACTIVE_SHORTLIST_LIMIT,
    RESOLUTION_REJECTED_SHORTLIST_LIMIT,
    RESOLUTION_SHORTLIST_LIMIT,
    RawCandidate,
    _resolve_candidates,  # pyright: ignore[reportPrivateUsage]
    distill_session,
)
from therapy.knowledge.embeddings import EmbeddingBackend, EmbeddingMetadata
from therapy.knowledge.user_model import (
    GRADUATION_MIN_OCCURRENCES,
    GRADUATION_MIN_SESSIONS,
    UserModel,
)
from therapy.memory.store import MemoryStore
from therapy.observability.metrics import INSTRUMENT_INDEX

pytestmark = pytest.mark.unit


def _make_session(
    store: MemoryStore,
    user_texts: Sequence[str],
    *,
    language: str = "en",
) -> tuple[str, list[dict[str, object]]]:
    session_id = store.create_session()
    turns: list[dict[str, object]] = []
    for text in user_texts:
        tid = store.add_turn(session_id, "user", "text", language, text)
        turns.append({"id": tid, "role": "user", "text": text, "language": language})
    return session_id, turns


class _StaticVectorEmbedder(EmbeddingBackend):
    def __init__(self, vectors_by_text: Mapping[str, list[float]]) -> None:
        self._vectors = {k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_text.items()}
        self.embed_doc_calls = 0

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata("static-test", "v1", 4)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vectors.get(text, np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        self.embed_doc_calls += 1
        return [
            self._vectors.get(t, np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
            for t in texts
        ]


class _FailingEmbedder(EmbeddingBackend):
    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata("failing-test", "v1", 4)

    def embed_query(self, text: str) -> np.ndarray:
        del text
        raise InferenceUnavailable("embedder offline")

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        del texts
        raise InferenceUnavailable("embedder offline")


def _resolution_outcomes(metric_calls: Sequence[MetricCall]) -> list[str]:
    return [
        str(attrs.get("outcome"))
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_resolutions_total"
    ]


def test_graduation_floor_and_manifest_constants_are_consistent() -> None:
    assert GRADUATION_MIN_OCCURRENCES == 3
    assert GRADUATION_MIN_SESSIONS == 2
    assert RESOLUTION_ACTIVE_SHORTLIST_LIMIT == 12
    assert RESOLUTION_REJECTED_SHORTLIST_LIMIT == 4
    assert RESOLUTION_SHORTLIST_LIMIT == RESOLUTION_ACTIVE_SHORTLIST_LIMIT

    spec = INSTRUMENT_INDEX["therapy_distillation_resolutions_total"]
    assert "rejected_quote_gate" in spec.attributes["outcome"]


def test_rejected_siblings_cannot_crowd_out_active_observation_in_shortlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    s1, t1 = _make_session(store, ["I unwind by walking alone near trees."])
    active_stmt = "User unwinds by walking alone outdoors"
    active_id = model.upsert_node(
        "pattern",
        active_stmt,
        source="conversation",
        quotes=[
            {
                "text": "I unwind by walking alone near trees.",
                "session_id": s1,
                "language": "en",
                "turn_id": cast(int, t1[0]["id"]),
            }
        ],
        session_id=s1,
    )
    assert active_id is not None

    cand_stmt = "User recharges through solo walks in nature"
    vectors: dict[str, list[float]] = {
        cand_stmt: [1.0, 0.0, 0.0, 0.0],
        active_stmt: [0.85, 0.52, 0.0, 0.0],
    }
    rejected_ids: list[int] = []
    # Seed 16 rejected rows + 1 active row = 17 (> 16 combined budget -> enters ranked embedding path!).
    for i in range(16):
        stmt = f"Rejected related claim {i}"
        nid = model.upsert_node(
            "pattern",
            stmt,
            source="conversation",
            quotes=[{"text": f"Rejected quote {i}", "session_id": s1, "language": "en"}],
            session_id=s1,
        )
        assert nid is not None
        with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (nid,))
        rejected_ids.append(nid)
        # Higher cosine than active_stmt so a flat shortlist would fill entirely with rejected rows.
        vectors[stmt] = [0.99 - i * 0.004, 0.14 + i * 0.01, 0.0, 0.0]

    seen_ids: list[int] = []

    async def capture_resolver(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        for entry in cast(Sequence[Mapping[str, object]], items[0]["shortlist"]):
            seen_ids.append(cast(int, entry["id"]))
        return {}

    s2, t2 = _make_session(store, ["Solo walks in nature help me recharge."])
    cand = {
        "kind": "node",
        "type": "pattern",
        "statement": cand_stmt,
        "quotes": [
            {
                "text": "Solo walks in nature help me recharge.",
                "language": "en",
                "session_id": s2,
                "turn_id": cast(int, t2[0]["id"]),
            }
        ],
        "aliases": [],
        "never_initiate": False,
    }
    asyncio.run(
        _resolve_candidates(
            model,
            [cast(object, cand)],  # type: ignore[list-item]
            t2,
            resolver=capture_resolver,
            embedder=_StaticVectorEmbedder(vectors),
        )
    )

    assert active_id in seen_ids
    shortlisted_rejected = [nid for nid in seen_ids if nid in set(rejected_ids)]
    assert len(shortlisted_rejected) == RESOLUTION_REJECTED_SHORTLIST_LIMIT
    assert len(seen_ids) == 1 + RESOLUTION_REJECTED_SHORTLIST_LIMIT


def test_active_nodes_cannot_crowd_out_rejected_guard_and_reopen_rejected_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """In a busy graph (>12 active nodes), a rejected guard still gets a reserved slot."""
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    s1, _ = _make_session(store, ["Seed session"])

    cand_stmt = "User hates morning routines"
    vectors: dict[str, list[float]] = {cand_stmt: [1.0, 0.0, 0.0, 0.0]}

    # 16 active nodes + 1 rejected node = 17 (>16 combined budget -> enters ranked embedding path!).
    for i in range(16):
        stmt = f"Active experiential theme {i}"
        nid = model.upsert_node(
            "pattern",
            stmt,
            source="conversation",
            quotes=[{"text": f"Active quote {i}", "session_id": s1, "language": "en"}],
            session_id=s1,
        )
        assert nid is not None
        vectors[stmt] = [0.98 - i * 0.005, 0.20, 0.0, 0.0]

    rej_stmt = "User dislikes structured mornings"
    rej_id = model.upsert_node(
        "pattern",
        rej_stmt,
        source="conversation",
        quotes=[{"text": "I dislike mornings", "session_id": s1, "language": "en"}],
        session_id=s1,
    )
    assert rej_id is not None
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (rej_id,))
    # Lower cosine than all 15 active nodes -> flat top-12 would miss it!
    vectors[rej_stmt] = [0.70, 0.71, 0.0, 0.0]

    seen_ids: list[int] = []

    async def match_rejected(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        ids = [cast(int, entry["id"]) for entry in cast(Sequence[Mapping[str, object]], items[0]["shortlist"])]
        seen_ids.extend(ids)
        return {cast(int, items[0]["index"]): {"matches": [rej_id] if rej_id in ids else [], "opposites": []}}

    s2, t2 = _make_session(store, ["I really hate morning routines."])
    cand = {
        "kind": "node",
        "type": "pattern",
        "statement": cand_stmt,
        "quotes": [
            {
                "text": "I really hate morning routines.",
                "language": "en",
                "session_id": s2,
                "turn_id": cast(int, t2[0]["id"]),
            }
        ],
        "aliases": [],
        "never_initiate": False,
    }
    resolved = asyncio.run(
        _resolve_candidates(
            model,
            [cast(object, cand)],  # type: ignore[list-item]
            t2,
            resolver=match_rejected,
            embedder=_StaticVectorEmbedder(vectors),
        )
    )

    assert rej_id in seen_ids
    assert len(seen_ids) == RESOLUTION_ACTIVE_SHORTLIST_LIMIT + 1
    assert resolved[0].get("resolution_dropped") == "dropped_rejected"
    assert _resolution_outcomes(metric_calls) == ["dropped_rejected"]


def test_previously_rejected_needs_revalidation_row_uses_rejected_bucket_in_ranked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sol R1 P2: Covers the ranked embedding path (`len(existing) > 16`) for historical rejection."""
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    s1, _ = _make_session(store, ["Seed"])

    cand_stmt = "User values quiet mornings"
    vectors: dict[str, list[float]] = {cand_stmt: [1.0, 0.0, 0.0, 0.0]}

    # 14 active nodes + 1 historically-rejected needs_revalidation + 4 rejected = 19 (>16 -> ranked path).
    active_ids: list[int] = []
    for i in range(RESOLUTION_ACTIVE_SHORTLIST_LIMIT + 2):
        stmt = f"Active theme {i}"
        nid = model.upsert_node(
            "pattern",
            stmt,
            source="conversation",
            quotes=[{"text": f"q {i}", "session_id": s1, "language": "en"}],
            session_id=s1,
        )
        assert nid is not None
        active_ids.append(nid)
        # Top 12 active have slightly lower cosine than reval_stmt, so if reval_stmt were
        # mistakenly placed in the active pool it would displace active_ids[11]!
        vectors[stmt] = [0.92 - i * 0.005, 0.39 + i * 0.005, 0.0, 0.0]

    reval_stmt = "Previously rejected now needs_revalidation"
    reval_id = model.upsert_node(
        "pattern",
        reval_stmt,
        source="conversation",
        quotes=[{"text": "old rejected", "session_id": s1, "language": "en"}],
        session_id=s1,
    )
    assert reval_id is not None
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE nodes SET status = 'needs_revalidation' WHERE id = ?", (reval_id,))
        db.execute(
            """
            INSERT INTO lifecycle_events (claim_kind, claim_id, from_status, to_status, event_type, created_at)
            VALUES ('node', ?, 'proposed', 'rejected', 'user_rejected', '2026-12-01T00:00:00+00:00')
            """,
            (reval_id,),
        )
    vectors[reval_stmt] = [0.99, 0.14, 0.0, 0.0]

    plain_rejected_ids: list[int] = []
    for i in range(RESOLUTION_REJECTED_SHORTLIST_LIMIT):
        stmt = f"Plain rejected {i}"
        nid = model.upsert_node(
            "pattern",
            stmt,
            source="conversation",
            quotes=[{"text": f"pr {i}", "session_id": s1, "language": "en"}],
            session_id=s1,
        )
        assert nid is not None
        with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (nid,))
        plain_rejected_ids.append(nid)
        vectors[stmt] = [0.80 - i * 0.01, 0.60, 0.0, 0.0]

    seen_ids: list[int] = []

    async def capture_resolver(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        for entry in cast(Sequence[Mapping[str, object]], items[0]["shortlist"]):
            seen_ids.append(cast(int, entry["id"]))
        return {}

    s2, t2 = _make_session(store, ["Quiet mornings matter to me."])
    cand = {
        "kind": "node",
        "type": "pattern",
        "statement": cand_stmt,
        "quotes": [{"text": "Quiet mornings matter to me.", "language": "en", "session_id": s2, "turn_id": cast(int, t2[0]["id"])}],
        "aliases": [],
        "never_initiate": False,
    }
    emb = _StaticVectorEmbedder(vectors)
    asyncio.run(
        _resolve_candidates(
            model,
            [cast(object, cand)],  # type: ignore[list-item]
            t2,
            resolver=capture_resolver,
            embedder=emb,
        )
    )

    assert emb.embed_doc_calls == 1
    # Top 12 active nodes keep all 12 active slots; reval_id sits in the 4-slot rejected bucket
    # (displacing the lowest plain_rejected_ids[-1], NEVER displacing active_ids[11]).
    assert set(active_ids[:RESOLUTION_ACTIVE_SHORTLIST_LIMIT]).issubset(set(seen_ids))
    assert reval_id in seen_ids
    assert plain_rejected_ids[-1] not in seen_ids
    assert len(seen_ids) == RESOLUTION_ACTIVE_SHORTLIST_LIMIT + RESOLUTION_REJECTED_SHORTLIST_LIMIT


def test_p1_embedder_outage_never_restores_rejected_paraphrase_in_distill_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """Sol R1 P1 #1: Neither <=16 nor >16 rejected rows can be restored under a paraphrase on outage."""
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")

    # Case A: 5 rejected rows (<= 16 combined budget) -> unranked fast path reaches resolver
    # WITHOUT calling the failing embedder, dropping the paraphrase as dropped_rejected.
    dir_a = tmp_path / "case_a"
    store_a = MemoryStore(dir_a)
    model_a = UserModel(dir_a)
    s1a, _ = _make_session(store_a, ["Seed A"])
    rej_ids_a: list[int] = []
    for i in range(5):
        nid = model_a.upsert_node(
            "pattern",
            f"User dislikes morning alarm {i}",
            source="conversation",
            quotes=[{"text": f"rq {i}", "session_id": s1a, "language": "en"}],
            session_id=s1a,
        )
        assert nid is not None
        with model_a._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (nid,))
        rej_ids_a.append(nid)

    s2a, t2a = _make_session(store_a, ["Waking up to an alarm really bothers me."])

    async def ext_a(_tr: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User is bothered by waking up to alarms",
                "quotes": [{"text": "Waking up to an alarm really bothers me."}],
            }
        ]

    async def res_a(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        return {cast(int, items[0]["index"]): {"matches": [rej_ids_a[0]], "opposites": []}}

    asyncio.run(
        distill_session(
            model_a, t2a, s2a, extractor=ext_a, resolver=res_a, embedder=_FailingEmbedder()
        )
    )
    assert len(model_a.nodes(include_evidence=False)) == 5
    assert _resolution_outcomes(metric_calls) == ["dropped_rejected"]

    # Case B: 17 rejected rows (> 16 combined budget) + embedder outage -> fails closed
    # (records embedder_unavailable and drops candidate instead of restoring a paraphrase!).
    metric_calls.clear()
    dir_b = tmp_path / "case_b"
    store_b = MemoryStore(dir_b)
    model_b = UserModel(dir_b)
    s1b, _ = _make_session(store_b, ["Seed B"])
    for i in range(RESOLUTION_ACTIVE_SHORTLIST_LIMIT + RESOLUTION_REJECTED_SHORTLIST_LIMIT + 1):
        nid = model_b.upsert_node(
            "pattern",
            f"Rejected theme {i}",
            source="conversation",
            quotes=[{"text": f"rqb {i}", "session_id": s1b, "language": "en"}],
            session_id=s1b,
        )
        assert nid is not None
        with model_b._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (nid,))

    resolver_called = False

    async def spy_res(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        nonlocal resolver_called
        del items
        resolver_called = True
        return {}

    s2b, t2b = _make_session(store_b, ["Waking up to an alarm really bothers me."])
    asyncio.run(
        distill_session(
            model_b, t2b, s2b, extractor=ext_a, resolver=spy_res, embedder=_FailingEmbedder()
        )
    )
    assert resolver_called is False
    assert len(model_b.nodes(include_evidence=False)) == 17
    assert _resolution_outcomes(metric_calls) == ["embedder_unavailable"]


def test_p1_concurrent_rejection_during_resolver_await_drops_rejected_not_quote_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """Sol R1 P1 #2: Rejection during resolver await blocks new-node insert even on quote-gate miss."""
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    target_id: int | None = None
    for idx in range(3):
        sid, turns = _make_session(store, ["I cannot fall asleep when my mind is racing."])
        target_id = model.upsert_node(
            "pattern",
            "User cannot fall asleep easily at night",
            source="conversation",
            quotes=[
                {
                    "text": "I cannot fall asleep when my mind is racing.",
                    "session_id": sid,
                    "language": "en",
                    "turn_id": cast(int, turns[0]["id"]),
                }
            ],
            session_id=sid,
        )
        del idx
    assert target_id is not None
    assert model.propose(target_id)

    s2, t2 = _make_session(store, ["I lie awake for hours every night staring at the ceiling."])

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User lies awake for hours at night",
                "quotes": [{"text": "I lie awake for hours every night staring at the ceiling."}],
            }
        ]

    async def interleaving_resolver(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        # User rejects the proposed target while the LLM resolver call is in flight!
        assert model.reject_node(target_id)
        return {cast(int, items[0]["index"]): {"matches": [target_id], "opposites": []}}

    asyncio.run(
        distill_session(model, t2, s2, extractor=extractor, resolver=interleaving_resolver)
    )

    # Must NOT miscount as rejected_quote_gate or insert a new node!
    assert len(model.nodes(include_evidence=False)) == 1
    assert model.get_node(target_id)["status"] == "rejected"  # type: ignore[index]
    assert _resolution_outcomes(metric_calls) == ["dropped_rejected"]


def test_quote_gate_rejection_emits_distinct_telemetry_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    s1, t1 = _make_session(store, ["I cannot fall asleep when my mind is racing."])
    target_id = model.upsert_node(
        "pattern",
        "User cannot fall asleep easily at night",
        source="conversation",
        quotes=[
            {
                "text": "I cannot fall asleep when my mind is racing.",
                "session_id": s1,
                "language": "en",
                "turn_id": cast(int, t1[0]["id"]),
            }
        ],
        session_id=s1,
    )
    assert target_id is not None

    s2, t2 = _make_session(store, ["I lie awake for hours every night staring at the ceiling."])

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User lies awake for hours at night",
                "quotes": [{"text": "I lie awake for hours every night staring at the ceiling."}],
            }
        ]

    async def resolver(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        return {cast(int, items[0]["index"]): {"matches": [target_id], "opposites": []}}

    asyncio.run(distill_session(model, t2, s2, extractor=extractor, resolver=resolver))

    # Existing graph safety preserved (quote gate still blocked merge),
    # AND telemetry distinguishes rejected_quote_gate from genuine new!
    assert len(model.nodes(include_evidence=False)) == 2
    assert _resolution_outcomes(metric_calls) == ["rejected_quote_gate"]


def test_unmatched_resolver_decision_still_emits_new_telemetry_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    s1, t1 = _make_session(store, ["I enjoy gardening on Sundays."])
    assert model.upsert_node(
        "preference",
        "User enjoys gardening on Sundays",
        source="conversation",
        quotes=[{"text": "I enjoy gardening on Sundays.", "session_id": s1, "language": "en", "turn_id": cast(int, t1[0]["id"])}],
        session_id=s1,
    )

    s2, t2 = _make_session(store, ["I prefer tea over coffee in the afternoon."])

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "preference",
                "statement": "User prefers tea over coffee in the afternoon",
                "quotes": [{"text": "I prefer tea over coffee in the afternoon."}],
            }
        ]

    async def resolver(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        return {cast(int, items[0]["index"]): {"matches": [], "opposites": []}}

    asyncio.run(distill_session(model, t2, s2, extractor=extractor, resolver=resolver))

    assert len(model.nodes(include_evidence=False)) == 2
    assert _resolution_outcomes(metric_calls) == ["new"]
