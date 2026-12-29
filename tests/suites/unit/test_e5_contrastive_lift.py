"""Unit tests for Phase 0 PR 0B: multilingual query-anchored contrastive lift in ContextAssembler.

Covers anisotropic e5-small-like spaces where raw cosine similarity sits in 0.71-0.83
even for unrelated EN/PT/ES pairs, verifying that query-anchored `max_a` contrastive
lift (`sim - max(cos(anchor_q, doc)) >= margin`) separates true semantic matches from
unrelated negative controls across:
  1. Proposed insight semantic adjacency (`_semantic_adjacent_proposed_ids`)
  2. Turn-chunk semantic fallback (`_chunk_search` / `search_conversations`)
  3. Episode summary semantic fallback (`search_conversations`)
  4. Non-anisotropic / synthetic test embedders (`CrowdedEmbedder`) backward compatibility
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from therapy.knowledge.context import (
    _SEMANTIC_BASELINE_ANCHORS,  # pyright: ignore[reportPrivateUsage]
    PROPOSED_INSIGHT_SEMANTIC_MARGIN,
    PROPOSED_INSIGHT_SEMANTIC_THRESHOLD,
    SEMANTIC_CONTRASTIVE_MARGIN,
    ContextAssembler,
    ContextBudget,
)
from therapy.knowledge.embeddings import MODEL_NAME, EmbeddingMetadata
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore

pytestmark = pytest.mark.unit


class _AnisotropicE5LikeEmbedder:
    """Deterministic unit-norm embedder mimicking real multilingual-e5-small anisotropy.

    All texts share a strong common cone component (`v[0]`), so even completely
    unrelated EN/PT/ES pairs score ~0.72-0.83 raw cosine (clearing raw 0.46/0.52
    and even 0.80!). True topic matches align on a topic axis (`v[1]` or `v[2]`),
    producing `lift_max` in `+0.12..+0.18` while unrelated controls sit in `-0.02..+0.035`.
    Also models the real asymmetry between `embed_query` (`query: `) and `embed_documents`
    (`passage: `), plus language-cone bias where PT/ES anchors sit closer to PT/ES docs
    than EN-only anchors do.
    """

    def __init__(
        self,
        *,
        model_name: str = MODEL_NAME,
        fail_anchor_query: bool = False,
    ) -> None:
        self._model_name = model_name
        self._fail_anchor_query = fail_anchor_query
        self.anchor_query_calls = 0

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(self._model_name, "e5-sim", 6)

    @staticmethod
    def _norm(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float32)
        return arr / np.linalg.norm(arr)

    @staticmethod
    def _lang_bucket(text: str) -> str:
        low = text.casefold()
        if any(w in low for w in ("fran", "retâng", "chefe", "mãe", "parque", "arquiteto", "dormi", "saudade")):
            return "pt"
        if any(w in low for w in ("francia", "rectáng", "pareja", "domingo", "guitarra", "colegio")):
            return "es"
        return "en"

    def embed_query(self, text: str) -> np.ndarray:
        if text in _SEMANTIC_BASELINE_ANCHORS:
            self.anchor_query_calls += 1
            if self._fail_anchor_query:
                raise RuntimeError("anchor embed unavailable")
        low = text.casefold()
        lang = self._lang_bucket(text)
        # Base cone [0] + language cone [3]=pt, [4]=es, [5]=en.
        # Matches real e5-small geometry: same-lang neutral ~0.77-0.80, cross-lang neutral ~0.72-0.75,
        # cross-lang TP ~0.85-0.88 (lift_max >= +0.12), same-lang TP ~0.90-0.92 (lift_max >= +0.13).
        v = [0.80, 0.0, 0.0, 0.0, 0.0, 0.0]
        if lang == "pt":
            v[3] = 0.22
        elif lang == "es":
            v[4] = 0.22
        else:
            v[5] = 0.20
        # Topic axes: [1]=work exhaustion/burnout, [2]=insomnia/sleep.
        if any(w in low for w in ("exhaust", "meeting", "burnout", "sobrecarreg", "chefe", "ansioso")):
            v[1] = 0.62
        elif any(w in low for w in ("insomn", "dormir", "dormi", "sleep", "awake")):
            v[2] = 0.62
        return self._norm(v)

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for text in texts:
            low = text.casefold()
            lang = self._lang_bucket(text)
            v = [0.78, 0.0, 0.0, 0.0, 0.0, 0.0]
            if lang == "pt":
                v[3] = 0.25
            elif lang == "es":
                v[4] = 0.25
            else:
                v[5] = 0.22
            if any(w in low for w in ("exhaust", "meeting", "burnout", "chefe", "ansiedad", "aging mother")):
                v[1] = 0.65
            elif any(w in low for w in ("insomn", "dormir", "sleep", "pareja")):
                v[2] = 0.65
            out.append(self._norm(v))
        return out


def _seed_proposed_node(model: UserModel, statement: str) -> int:
    nid: int | None = None
    for sid in ("s1", "s1", "s2"):
        nid = model.upsert_node("pattern", statement, session_id=sid)
    assert nid is not None
    assert model.propose(nid)
    return nid


def test_multilingual_anchors_cover_en_pt_es_and_margin_is_calibrated() -> None:
    joined = " ".join(_SEMANTIC_BASELINE_ANCHORS).casefold()
    assert "france" in joined
    assert "frança" in joined
    assert "francia" in joined
    assert math.isclose(SEMANTIC_CONTRASTIVE_MARGIN, 0.07)
    assert math.isclose(PROPOSED_INSIGHT_SEMANTIC_MARGIN, 0.07)
    assert PROPOSED_INSIGHT_SEMANTIC_THRESHOLD >= 0.80


def test_proposed_insight_uses_query_anchored_max_lift_and_blocks_pt_es_false_positives(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

    # Portuguese unrelated doc scores >0.82 raw cosine with Portuguese query due to
    # shared PT cone + global anisotropy, yet has near-zero max_a contrastive lift.
    unrelated_pt_id = _seed_proposed_node(
        model, "Trabalha como arquiteto em São Paulo."
    )
    related_pt_id = _seed_proposed_node(
        model, "Sente ansiedade ao falar com o chefe no trabalho."
    )

    assembler = ContextAssembler(model, store, embedder=emb)
    # 1. Unrelated PT query ("Não dormi bem ontem à noite") must NOT match the architect node.
    res_neg = assembler.assemble("Não dormi bem ontem à noite", store.create_session())
    assert res_neg["insight"] is None

    # 2. True PT topical match ("Estou muito ansioso antes de conversar com meu chefe") MUST surface.
    res_pos = assembler.assemble(
        "Estou muito ansioso antes de conversar com meu chefe", store.create_session()
    )
    assert res_pos["insight"] is not None
    assert res_pos["insight"]["claim_id"] == related_pt_id
    assert res_pos["insight"]["claim_id"] != unrelated_pt_id
    # Anchors must be embedded via embed_query (query space) and cached across calls!
    assert emb.anchor_query_calls == len(_SEMANTIC_BASELINE_ANCHORS)


def test_search_conversations_semantic_fallback_rejects_anisotropic_negatives_and_keeps_tps(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

    # Past session 1: unrelated Portuguese architect session (no keyword overlap, high raw cosine).
    s_unrel = store.create_session()
    store.add_turn(s_unrel, "user", "text", "pt", "Trabalha como arquiteto em São Paulo.")
    store.end_session(s_unrel, "Trabalha como arquiteto em São Paulo.")

    # Past session 2: true work-burnout session.
    s_rel = store.create_session()
    store.add_turn(
        s_rel,
        "user",
        "text",
        "en",
        "Late evening work meetings drain my energy every week.",
    )
    store.end_session(s_rel, "Late evening work meetings drain my energy.")

    assembler = ContextAssembler(model, store, embedder=emb)
    live_sid = store.create_session()

    # Unrelated Portuguese query with zero lexical hits: raw cosine to s_unrel is ~0.82
    # (> episode_threshold 0.52), but contrastive lift is near 0 -> must return nothing found!
    neg_out = assembler.search_conversations(
        {"query": "Gosta de correr no parque aos sábados"},
        topic="Lembra disso?",
        session_id=live_sid,
    )
    assert "arquiteto" not in neg_out
    assert "evening work meetings" not in neg_out
    assert neg_out == "No earlier conversation matches."

    # True cross-lingual PT->EN topical query with zero exact shared words MUST still find s_rel!
    pos_out = assembler.search_conversations(
        {"query": "Estou sobrecarregado com o chefe"},
        topic="Lembra disso?",
        session_id=live_sid,
    )
    assert s_rel in pos_out
    assert "arquiteto" not in pos_out


def test_episode_summary_fallback_rejects_anisotropic_negative_when_chunks_empty(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

    # Session with a non-matching turn + summary (keeps session shareable while testing summary fallback).
    s_unrel = store.create_session()
    store.add_turn(s_unrel, "user", "text", "pt", "Olá.")
    store.end_session(s_unrel, "Trabalha como arquiteto em São Paulo.")

    s_rel = store.create_session()
    store.add_turn(s_rel, "user", "text", "en", "Hello.")
    store.end_session(s_rel, "Caring for aging mother causes heavy emotional exhaustion.")

    assembler = ContextAssembler(model, store, embedder=emb)
    live_sid = store.create_session()

    neg = assembler.search_conversations(
        {"query": "Gosta de correr no parque"},
        topic="Lembra?",
        session_id=live_sid,
    )
    assert "arquiteto" not in neg
    assert neg == "No earlier conversation matches."

    pos = assembler.search_conversations(
        {"query": "Estou sobrecarregado cuidando da minha mãe"},
        topic="Lembra?",
        session_id=live_sid,
    )
    assert s_rel in pos
    assert "arquiteto" not in pos


def test_contrastive_margin_can_be_configured_and_gracefully_degrades_if_anchors_fail(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder(fail_anchor_query=True)

    s_rel = store.create_session()
    store.add_turn(s_rel, "user", "text", "en", "Hello.")
    store.end_session(s_rel, "Late evening work meetings drain my energy.")

    assembler = ContextAssembler(
        model,
        store,
        embedder=emb,
        budget=ContextBudget(episode_threshold=0.52, contrastive_margin=0.07),
    )
    # When anchor embedding fails, retrieval degrades cleanly to threshold-only rather than crashing.
    out = assembler.search_conversations(
        {"query": "burnout overload"},
        topic="Remember?",
        session_id=store.create_session(),
    )
    assert s_rel in out


def test_contrastive_lift_does_not_break_non_anisotropic_embedder(tmp_path: Path) -> None:
    """Synthetic orthogonal/crowded test embedders stay compatible when not using e5-small."""
    from tests.suites.integration.test_context_relevance import CrowdedEmbedder

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "pt", "Comprei um veleiro chamado Aurora.")
    store.end_session(sid, "The user bought a sailboat.")

    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    # Mirrors test_memory_search::test_a_merely_similar_conversation_is_offered_as_possibly_unrelated
    out = assembler.search_conversations(
        {"query": "submarine"},
        topic="Lembra?",
        session_id=store.create_session(),
    )
    assert out.startswith("No earlier conversation contains those words.")


def test_max_anchor_blocks_same_language_negative_that_mean_anchor_would_leak(
    tmp_path: Path,
) -> None:
    """Specifically kills the mean_a regression on NEG-ES-2 / NEG-PT-2 geometry.

    When an unrelated Spanish document aligns strongly with the Spanish language cone
    (`cos(es_q, es_doc) = 0.822`, `cos(es_anchor, es_doc) = 0.791`, `cos(en/pt_anchor, es_doc) = 0.725`),
    `lift_mean` reaches `+0.078` (>= `0.07`, false positive!) whereas `lift_max` is `+0.031`
    (< `0.07`, cleanly rejected).
    """

    class _LangConeSkewEmbedder:
        @property
        def metadata(self) -> EmbeddingMetadata:
            return EmbeddingMetadata(MODEL_NAME, "lang-cone-skew", 4)

        @staticmethod
        def _v(vals: list[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=np.float32)
            return arr / np.linalg.norm(arr)

        def embed_query(self, text: str) -> np.ndarray:
            low = text.casefold()
            if "francia" in low or "rectáng" in low or "almorc" in low:
                # Spanish query cone: shares strong axis [1] with Spanish doc.
                return self._v([0.72, 0.69, 0.0, 0.0])
            # EN/PT anchors: orthogonal to Spanish axis [1], lowering mean_a.
            return self._v([0.72, 0.0, 0.69, 0.0])

        def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
            # Unrelated Spanish doc sits in Spanish cone (slightly higher raw sim to es query).
            return [self._v([0.76, 0.65, 0.0, 0.0]) for _ in texts]

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    _seed_proposed_node(model, "Prefiere respuestas breves y directas.")
    assembler = ContextAssembler(model, store, embedder=_LangConeSkewEmbedder())
    res = assembler.assemble("Hoy almorcé con mis amigos del colegio", store.create_session())
    assert res["insight"] is None
