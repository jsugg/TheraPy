"""Unit tests for Phase 0 PR 0B: multilingual query-anchored contrastive lift in ContextAssembler.

Covers anisotropic e5-small-like spaces where raw cosine similarity sits in 0.71-0.83
even for unrelated EN/PT/ES pairs, verifying that query-anchored `max_a` contrastive
lift (`sim - max(cos(off_topic_anchor_q, doc)) >= margin`) separates true semantic
matches from unrelated negative controls across:
  1. Proposed insight semantic adjacency (`_semantic_adjacent_proposed_ids`)
  2. Turn-chunk semantic fallback (`_chunk_search` / `search_conversations`), asserting
     the quoted user turn that only `_chunk_search` emits
  3. Episode summary semantic fallback (`search_conversations`)
  4. P0: Anchor-topic blind spot exclusion across cross-language queries with zero
     keyword overlap (e.g. PT query on France's capital vs. EN Paris passage)
  5. P1: Shared process-wide production anchor cache, prewarm outside live recall,
     single-flight concurrent fill, and single-attempt failure latch per recall
     (still retrying cleanly on a later recall)
  6. P2: Legacy non-E5 passage-space mean + 0.04 margin on proposed insight adjacency
     (tested with `CrowdedEmbedder`), anchor shape/finiteness/norm validation, and
     short EN/PT/ES queries
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from therapy.knowledge.context import (
    _ANCHOR_FILL_FAILED_AT,  # pyright: ignore[reportPrivateUsage]
    _SEMANTIC_BASELINE_ANCHORS,  # pyright: ignore[reportPrivateUsage]
    _SHARED_E5_ANCHOR_CACHE,  # pyright: ignore[reportPrivateUsage]
    PROPOSED_INSIGHT_SEMANTIC_MARGIN,
    PROPOSED_INSIGHT_SEMANTIC_THRESHOLD,
    SEMANTIC_CONTRASTIVE_MARGIN,
    ContextAssembler,
    warm_semantic_anchors,
)
from therapy.knowledge.embeddings import (
    MODEL_DIMENSION,
    MODEL_NAME,
    MODEL_REVISION,
    EmbeddingMetadata,
    InferenceEmbeddingBackend,
    recall_deadline,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore

pytestmark = pytest.mark.unit


class _AnisotropicE5LikeEmbedder:
    """Deterministic unit-norm embedder mimicking real multilingual-e5-small anisotropy.

    Axes:
      [0]: shared global anisotropy cone
      [1]: work exhaustion / burnout topic
      [2]: insomnia / sleep topic
      [3]: Portuguese language cone
      [4]: Spanish language cone
      [5]: English language cone
      [6]: France / Paris anchor topic (for P0 blind-spot regression testing)
    """

    def __init__(
        self,
        *,
        model_name: str = MODEL_NAME,
        fail_anchor_query: bool = False,
        fail_until_attempt: int = 0,
        anchor_delay_s: float = 0.0,
    ) -> None:
        self._model_name = model_name
        self._fail_anchor_query = fail_anchor_query
        self._fail_until_attempt = fail_until_attempt
        self._anchor_delay_s = anchor_delay_s
        self._lock = threading.Lock()
        self.anchor_query_calls = 0
        self.anchor_attempts = 0

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(self._model_name, "e5-sim", 11)

    @staticmethod
    def _norm(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float32)
        return arr / np.linalg.norm(arr)

    @staticmethod
    def _lang_bucket(text: str) -> str:
        low = text.casefold()
        if any(
            w in low
            for w in ("fran", "retâng", "água", "chefe", "mãe", "parque", "arquiteto", "dormi", "tempo bom")
        ):
            return "pt"
        if any(
            w in low
            for w in ("francia", "rectáng", "agua", "pareja", "domingo", "guitarra", "colegio", "buen día")
        ):
            return "es"
        return "en"

    def embed_query(self, text: str) -> np.ndarray:
        if text in _SEMANTIC_BASELINE_ANCHORS:
            with self._lock:
                self.anchor_query_calls += 1
                if text == _SEMANTIC_BASELINE_ANCHORS[0]:
                    self.anchor_attempts += 1
                attempt = self.anchor_attempts
            if self._anchor_delay_s > 0.0:
                time.sleep(self._anchor_delay_s)
            if self._fail_anchor_query or (
                self._fail_until_attempt > 0 and attempt <= self._fail_until_attempt
            ):
                raise RuntimeError("anchor embed unavailable")
        low = text.casefold()
        lang = self._lang_bucket(text)
        # [0]=global cone, [1]=burnout, [2]=sleep, [3]=pt, [4]=es, [5]=en,
        # [6]=france/paris, [7]=rectangle, [8]=boiling water,
        # [9]=misc query topic, [10]=misc doc topic
        v = [0.80, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if lang == "pt":
            v[3] = 0.22
        elif lang == "es":
            v[4] = 0.22
        else:
            v[5] = 0.20
        if any(w in low for w in ("exhaust", "meeting", "burnout", "sobrecarreg", "chefe", "ansios")):
            v[1] = 0.62
        elif any(w in low for w in ("insomn", "dormir", "dormi", "sleep", "awake")):
            v[2] = 0.62
        elif any(w in low for w in ("france", "frança", "francia", "paris")):
            v[6] = 0.62
        elif any(w in low for w in ("rectangle", "retângulo", "rectángulo")):
            v[7] = 0.62
        elif any(w in low for w in ("water", "água", "agua")):
            v[8] = 0.62
        else:
            v[9] = 0.62
        return self._norm(v)

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for text in texts:
            low = text.casefold()
            lang = self._lang_bucket(text)
            v = [0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            if lang == "pt":
                v[3] = 0.25
            elif lang == "es":
                v[4] = 0.25
            else:
                v[5] = 0.22
            if any(
                w in low for w in ("exhaust", "meeting", "burnout", "chefe", "ansiedad", "aging mother")
            ):
                v[1] = 0.65
            elif any(w in low for w in ("insomn", "dormir", "sleep", "pareja")):
                v[2] = 0.65
            elif any(w in low for w in ("france", "paris", "eiffel", "seine")):
                v[6] = 0.65
            elif any(w in low for w in ("rectangle", "retângulo", "rectángulo")):
                v[7] = 0.65
            elif any(w in low for w in ("water", "água", "agua")):
                v[8] = 0.65
            else:
                v[10] = 0.65
            out.append(self._norm(v))
        return out


def _seed_proposed_node(model: UserModel, statement: str) -> int:
    nid: int | None = None
    for sid in ("s1", "s1", "s2"):
        nid = model.upsert_node("pattern", statement, session_id=sid)
    assert nid is not None
    assert model.propose(nid)
    return nid


def test_multilingual_anchors_cover_en_pt_es_symmetrically_and_margins_are_separated() -> None:
    joined = " ".join(_SEMANTIC_BASELINE_ANCHORS).casefold()
    assert len(_SEMANTIC_BASELINE_ANCHORS) == 9
    for token in ("france", "frança", "francia", "rectangle", "retângulo", "rectángulo", "water", "água", "agua"):
        assert token in joined
    assert math.isclose(PROPOSED_INSIGHT_SEMANTIC_MARGIN, 0.04)
    assert math.isclose(SEMANTIC_CONTRASTIVE_MARGIN, 0.07)
    assert PROPOSED_INSIGHT_SEMANTIC_THRESHOLD >= 0.80


def test_proposed_insight_uses_query_anchored_max_lift_and_blocks_pt_es_false_positives(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

    unrelated_pt_id = _seed_proposed_node(model, "Trabalha como arquiteto em São Paulo.")
    related_pt_id = _seed_proposed_node(model, "Sente ansiedade ao falar com o chefe no trabalho.")

    assembler = ContextAssembler(model, store, embedder=emb)
    res_neg = assembler.assemble("Não dormi bem ontem à noite", store.create_session())
    assert res_neg["insight"] is None

    res_pos = assembler.assemble(
        "Estou muito ansioso antes de conversar com meu chefe", store.create_session()
    )
    assert res_pos["insight"] is not None
    assert res_pos["insight"]["claim_id"] == related_pt_id
    assert res_pos["insight"]["claim_id"] != unrelated_pt_id
    # Anchors embedded via embed_query once and reused across calls & assemblers sharing emb.
    assert emb.anchor_query_calls == len(_SEMANTIC_BASELINE_ANCHORS)
    sleep_pt_id = _seed_proposed_node(model, "Tiene insomnio después de discutir con su pareja.")
    second_assembler = ContextAssembler(model, store, embedder=emb)
    res_pos2 = second_assembler.assemble("insomnio pareja", store.create_session())
    assert res_pos2["insight"] is not None
    assert res_pos2["insight"]["claim_id"] == sleep_pt_id
    assert emb.anchor_query_calls == len(_SEMANTIC_BASELINE_ANCHORS)


def test_search_conversations_chunk_search_rejects_negatives_and_quotes_user_turn(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

    s_unrel = store.create_session()
    store.add_turn(s_unrel, "user", "text", "pt", "Trabalha como arquiteto em São Paulo.")
    store.end_session(s_unrel, "Trabalha como arquiteto em São Paulo.")

    s_rel = store.create_session()
    quoted_turn = "Late evening work meetings drain my energy every week."
    store.add_turn(s_rel, "user", "text", "en", quoted_turn)
    store.end_session(s_rel, "The user discussed weekly schedule pressure.")

    assembler = ContextAssembler(model, store, embedder=emb)
    live_sid = store.create_session()

    for unrelated_query in ("Gosta de correr no parque aos sábados", "tempo bom", "buen día"):
        neg_out = assembler.search_conversations(
            {"query": unrelated_query},
            topic="Lembra disso?",
            session_id=live_sid,
        )
        assert "arquiteto" not in neg_out
        assert quoted_turn not in neg_out
        assert neg_out == "No earlier conversation matches."

    # True cross-lingual PT->EN and short queries must return the quoted user turn from _chunk_search!
    for related_query in ("Estou sobrecarregado com o chefe", "work burnout"):
        pos_out = assembler.search_conversations(
            {"query": related_query},
            topic="Lembra disso?",
            session_id=live_sid,
        )
        assert s_rel in pos_out
        assert f'The user said: "{quoted_turn}"' in pos_out
        assert "arquiteto" not in pos_out


def test_episode_summary_fallback_rejects_anisotropic_negative_when_chunks_miss(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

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


def test_p0_anchor_topic_query_cross_language_zero_keyword_overlap_is_not_blind_spotted(
    tmp_path: Path,
) -> None:
    """Sol R1 P0: Querying an anchor topic across languages must still retrieve matching turns."""
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    emb = _AnisotropicE5LikeEmbedder()

    s_paris = store.create_session()
    paris_turn = "Walking along the Seine near the Eiffel Tower was unforgettable."
    store.add_turn(s_paris, "user", "text", "en", paris_turn)
    store.end_session(s_paris, "Talked about a summer trip.")

    s_unrel = store.create_session()
    store.add_turn(s_unrel, "user", "text", "pt", "Trabalha como arquiteto em São Paulo.")
    store.end_session(s_unrel, "Trabalha como arquiteto em São Paulo.")

    assembler = ContextAssembler(model, store, embedder=emb)
    live_sid = store.create_session()

    # Zero keyword overlap between PT anchor query and EN Seine/Eiffel passage!
    out = assembler.search_conversations(
        {"query": "Qual é a capital da França?"},
        topic="Lembra?",
        session_id=live_sid,
    )
    assert s_paris in out
    assert f'The user said: "{paris_turn}"' in out
    assert s_unrel not in out
    assert "arquiteto" not in out


def test_p1_shared_production_cache_prewarms_outside_live_recall_and_dedupes_concurrent_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sol R1 P1: Production backends share one anchor cache and pay 0 anchor RPCs on live recall."""
    prod_key = (MODEL_NAME, MODEL_REVISION, MODEL_DIMENSION)
    saved = _SHARED_E5_ANCHOR_CACHE.pop(prod_key, None)
    try:
        calls: list[str] = []
        base_vec = np.zeros(MODEL_DIMENSION, dtype=np.float32)
        base_vec[0] = 1.0

        def fake_embed_query(self: InferenceEmbeddingBackend, text: str) -> np.ndarray:
            del self
            calls.append(text)
            vec = base_vec.copy()
            vec[1] = 0.1
            return vec / np.linalg.norm(vec)

        monkeypatch.setattr(InferenceEmbeddingBackend, "embed_query", fake_embed_query)
        backend_startup = InferenceEmbeddingBackend("/tmp/fake-inference.sock")
        warmed = warm_semantic_anchors(embedder=backend_startup)
        assert len(warmed) == len(_SEMANTIC_BASELINE_ANCHORS)
        assert len(calls) == len(_SEMANTIC_BASELINE_ANCHORS)

        # New connection builds a brand-new InferenceEmbeddingBackend & ContextAssembler:
        # resolving anchors MUST hit the shared process cache with 0 new RPCs!
        store = MemoryStore(tmp_path)
        model = UserModel(tmp_path)
        backend_conn2 = InferenceEmbeddingBackend("/tmp/fake-inference.sock")
        assembler2 = ContextAssembler(model, store, embedder=backend_conn2)
        cached = assembler2._resolve_semantic_anchors(query_space=True)  # pyright: ignore[reportPrivateUsage]
        assert len(cached) == len(_SEMANTIC_BASELINE_ANCHORS)
        assert len(calls) == len(_SEMANTIC_BASELINE_ANCHORS)
    finally:
        _SHARED_E5_ANCHOR_CACHE.pop(prod_key, None)
        if saved is not None:
            _SHARED_E5_ANCHOR_CACHE[prod_key] = saved


def test_p1_concurrent_cold_fill_is_single_flight_and_failure_latches_once_per_recall(
    tmp_path: Path,
) -> None:
    """Concurrent fills run once; a failed fill does not retry per candidate, but recovers next recall."""
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    # 1. Failure latches once per recall across multiple candidates, then recovers on next recall.
    flaky = _AnisotropicE5LikeEmbedder(fail_until_attempt=1)
    for i in range(4):
        sid = store.create_session()
        store.add_turn(sid, "user", "text", "pt", f"Trabalha como arquiteto número {i} em São Paulo.")
        store.end_session(sid, f"Arquiteto {i}.")
    assembler = ContextAssembler(model, store, embedder=flaky)
    live = store.create_session()

    # First recall fails anchor fill ONCE (1 call, NOT 4x9 = 36 retries!) and degrades cleanly.
    assembler.search_conversations({"query": "Gosta de correr no parque"}, topic="Lembra?", session_id=live)
    assert flaky.anchor_attempts == 1
    assert flaky.anchor_query_calls == 1

    # Second recall retries cleanly, succeeds, and rejects the unrelated architect sessions!
    out2 = assembler.search_conversations(
        {"query": "Gosta de correr no parque"}, topic="Lembra?", session_id=live
    )
    assert flaky.anchor_attempts == 2
    assert flaky.anchor_query_calls == 1 + len(_SEMANTIC_BASELINE_ANCHORS)
    assert out2 == "No earlier conversation matches."

    # 2. Single-flight deduplication across 4 concurrent threads sharing an unwarmed embedder.
    slow_emb = _AnisotropicE5LikeEmbedder(anchor_delay_s=0.01)
    barrier = threading.Barrier(4)
    results: list[int] = []

    def worker() -> None:
        a = ContextAssembler(model, store, embedder=slow_emb)
        barrier.wait()
        vecs = a._resolve_semantic_anchors(query_space=True)  # pyright: ignore[reportPrivateUsage]
        results.append(len(vecs))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert results == [len(_SEMANTIC_BASELINE_ANCHORS)] * 4
    assert slow_emb.anchor_query_calls == len(_SEMANTIC_BASELINE_ANCHORS)


def test_p2_non_e5_crowded_embedder_keeps_legacy_proposed_insight_and_search_behavior(
    tmp_path: Path,
) -> None:
    """Sol R1 P2a: CrowdedEmbedder keeps legacy passage-space mean + 0.04 on proposed insights."""
    from tests.suites.integration.test_context_relevance import CrowdedEmbedder

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "pt", "Comprei um veleiro chamado Aurora.")
    store.end_session(sid, "The user bought a sailboat.")

    # Proposed node about ceramics: CrowdedEmbedder gives ceramics=[1, 0], others=[1, 0.55].
    ceramics_id = _seed_proposed_node(model, "Ceramics class helps the user relax.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())

    # Unrelated turn does NOT trigger proposed insight under CrowdedEmbedder (lift=0 < 0.04).
    res_unrel = assembler.assemble("What is the boiling point of water?", store.create_session())
    assert res_unrel["insight"] is None

    # Ceramics turn DOES trigger proposed insight under CrowdedEmbedder.
    res_cer = assembler.assemble("I enjoyed my ceramics work today.", store.create_session())
    assert res_cer["insight"] is not None
    assert res_cer["insight"]["claim_id"] == ceramics_id

    # Non-E5 backend with distinct anchor vectors confirming legacy mean + 0.04 (not max + 0.07):
    # Anchor sims to doc are [0.85, 0.75, 0.75] -> mean=0.783, max=0.85.
    # Query sim to doc is 0.84 -> lift_mean=+0.057 (>= 0.04 -> PASS!), lift_max=-0.01 (< 0.07 -> would fail!).
    class _LegacyDistinctAnchorEmbedder:
        @property
        def metadata(self) -> EmbeddingMetadata:
            return EmbeddingMetadata("legacy-custom", "v1", 3)

        @staticmethod
        def _v(vals: list[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=np.float32)
            return arr / np.linalg.norm(arr)

        def embed_query(self, text: str) -> np.ndarray:
            del text
            return self._v([0.84, 0.54259, 0.0])

        def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            for text in texts:
                if "France" in text:
                    out.append(self._v([0.85, 0.0, 0.52678]))
                elif "rectangle" in text or "water" in text:
                    out.append(self._v([0.75, 0.0, 0.66144]))
                else:
                    out.append(self._v([1.0, 0.0, 0.0]))
            return out

    store_leg = MemoryStore(tmp_path / "legacy_dist")
    model_leg = UserModel(tmp_path / "legacy_dist")
    leg_id = _seed_proposed_node(model_leg, "Walking in the park helps me unwind.")
    leg_assembler = ContextAssembler(model_leg, store_leg, embedder=_LegacyDistinctAnchorEmbedder())
    res_leg = leg_assembler.assemble("I love taking evening strolls outdoors", store_leg.create_session())
    assert res_leg["insight"] is not None
    assert res_leg["insight"]["claim_id"] == leg_id


def test_r2_p1_lock_wait_bounds_to_recall_deadline_and_cooldown_prevents_retry_storm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sol R2 P1 #1: Cold fill lock honors recall_deadline and failed prod fills apply brief cooldown."""
    prod_key = (MODEL_NAME, MODEL_REVISION, MODEL_DIMENSION)
    saved_cache = _SHARED_E5_ANCHOR_CACHE.pop(prod_key, None)
    saved_failed = dict(_ANCHOR_FILL_FAILED_AT)
    _ANCHOR_FILL_FAILED_AT.clear()
    try:
        entered = threading.Event()
        release = threading.Event()
        fail_calls = 0

        def slow_failing_embed_query(self: InferenceEmbeddingBackend, text: str) -> np.ndarray:
            nonlocal fail_calls
            del self, text
            fail_calls += 1
            entered.set()
            release.wait(2.0)
            raise RuntimeError("inference down")

        monkeypatch.setattr(InferenceEmbeddingBackend, "embed_query", slow_failing_embed_query)
        store = MemoryStore(tmp_path)
        model = UserModel(tmp_path)
        a1 = ContextAssembler(model, store, embedder=InferenceEmbeddingBackend("/tmp/fake.sock"))
        a2 = ContextAssembler(model, store, embedder=InferenceEmbeddingBackend("/tmp/fake.sock"))

        t1 = threading.Thread(
            target=lambda: a1._resolve_semantic_anchors(query_space=True)  # pyright: ignore[reportPrivateUsage]
        )
        t1.start()
        assert entered.wait(2.0)

        # Caller 2 has a tight 30ms recall deadline -> must NOT block behind caller 1 for 2s!
        t0 = time.monotonic()
        with recall_deadline(0.03):
            res2 = a2._resolve_semantic_anchors(query_space=True)  # pyright: ignore[reportPrivateUsage]
        elapsed_s = time.monotonic() - t0
        assert res2 == ()
        assert elapsed_s < 0.25

        # Release caller 1 so it fails and records cooldown; immediate caller 3 must NOT re-hit RPC!
        release.set()
        t1.join(2.0)
        assert fail_calls == 1
        assert a2._resolve_semantic_anchors(query_space=True) == ()  # pyright: ignore[reportPrivateUsage]
        assert fail_calls == 1
    finally:
        _SHARED_E5_ANCHOR_CACHE.pop(prod_key, None)
        if saved_cache is not None:
            _SHARED_E5_ANCHOR_CACHE[prod_key] = saved_cache
        _ANCHOR_FILL_FAILED_AT.clear()
        _ANCHOR_FILL_FAILED_AT.update(saved_failed)


def test_r2_p1_search_resolves_failed_anchors_at_most_once_across_chunk_and_summary(
    tmp_path: Path,
) -> None:
    """Sol R2 P1 #2: Failed anchor fill during _chunk_search does NOT retry in summary fallback."""
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    # Session whose turn chunk falls below episode_threshold (orthogonal) OR fails anchor fill,
    # causing search_conversations to fall through from _chunk_search to episode summary fallback.
    class _ChunkBelowSummaryAboveFailingAnchors:
        def __init__(self) -> None:
            self.anchor_calls = 0

        @property
        def metadata(self) -> EmbeddingMetadata:
            return EmbeddingMetadata(MODEL_NAME, "r2-p1-2", 4)

        def embed_query(self, text: str) -> np.ndarray:
            if text in _SEMANTIC_BASELINE_ANCHORS:
                self.anchor_calls += 1
                raise RuntimeError("anchors failed")
            return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            for text in texts:
                if "turn-body" in text:
                    # Above 0.52 floor (0.80) so chunk search resolves anchors, fails once,
                    # and below-floor variant is also tested separately.
                    out.append(np.asarray([0.2, 0.98, 0.0, 0.0], dtype=np.float32))
                else:
                    # Episode summary above floor -> triggers anchor lookup ONCE in fallback!
                    out.append(np.asarray([0.9, 0.435, 0.0, 0.0], dtype=np.float32))
            return out

    # Subcase A: Both chunk AND summary below floor -> 0 anchor calls (kills eager resolution before floor!).
    s0 = store.create_session()
    store.add_turn(s0, "user", "text", "pt", "turn-body")
    store.end_session(s0, "low-summary")

    class _AllBelowFailingAnchors(_ChunkBelowSummaryAboveFailingAnchors):
        def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
            return [np.asarray([0.2, 0.98, 0.0, 0.0], dtype=np.float32) for _ in texts]

    emb_zero = _AllBelowFailingAnchors()
    assembler_zero = ContextAssembler(model, store, embedder=emb_zero)
    assembler_zero.search_conversations({"query": "assunto"}, topic="Lembra?", session_id=store.create_session())
    assert emb_zero.anchor_calls == 0

    # Subcase B: Chunk below floor (0 calls in _chunk_search) -> summary above floor tries ONCE.
    s1 = store.create_session()
    store.add_turn(s1, "user", "text", "pt", "turn-body")
    store.end_session(s1, "summary-body")
    emb_a = _ChunkBelowSummaryAboveFailingAnchors()
    assembler_a = ContextAssembler(model, store, embedder=emb_a)
    assembler_a.search_conversations({"query": "assunto"}, topic="Lembra?", session_id=store.create_session())
    assert emb_a.anchor_calls == 1

    # Subcase C: Even when chunk path returns empty after invoking resolve_anchors, the shared
    # per-recall latch prevents summary fallback from calling the failing anchor embedder a second time.
    emb_b = _ChunkBelowSummaryAboveFailingAnchors()
    assembler_b = ContextAssembler(model, store, embedder=emb_b)

    def _chunk_that_resolves_then_misses(
        past: object,
        rows: object,
        query: str,
        *,
        resolve_anchors: object = None,
    ) -> dict[str, list[tuple[str, int, str]]]:
        del past, rows, query
        if callable(resolve_anchors):
            resolve_anchors()
        return {}

    assembler_b._chunk_search = _chunk_that_resolves_then_misses  # type: ignore[method-assign]
    res_b = assembler_b.search_conversations({"query": "assunto"}, topic="Lembra?", session_id=store.create_session())
    assert s1 in res_b
    assert emb_b.anchor_calls == 1


def test_p2_anchor_validation_filters_non_finite_zero_norm_and_bad_shape_vectors() -> None:
    """Sol R1 P2b: Malformed anchor vectors from injected backends are ignored safely."""
    doc = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    query = np.asarray([0.9, 0.43589, 0.0, 0.0], dtype=np.float32)
    bad_anchors = [
        np.asarray([float("nan"), 0.0, 0.0, 0.0], dtype=np.float32),
        np.asarray([float("inf"), 0.0, 0.0, 0.0], dtype=np.float32),
        np.asarray([1e200, 1e200, 0.0, 0.0], dtype=np.float64),  # float64 L2 norm overflows to inf
        np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.asarray([1.0, 0.0], dtype=np.float32),
    ]
    # All invalid -> degrades cleanly to True (no NaN/inf poisoning or RuntimeWarning).
    for qvec in (query, None):
        assert ContextAssembler._passes_contrastive_lift(  # pyright: ignore[reportPrivateUsage]
            0.90,
            doc,
            query_vector=qvec,
            anchor_vecs=bad_anchors,
            margin=0.07,
            use_max=True,
        )
    # Mix of invalid + one valid high-baseline anchor -> valid anchor still enforces lift!
    high_anchor = np.asarray([0.98, 0.199, 0.0, 0.0], dtype=np.float32)
    assert not ContextAssembler._passes_contrastive_lift(  # pyright: ignore[reportPrivateUsage]
        0.90,
        doc,
        query_vector=None,
        anchor_vecs=[*bad_anchors, high_anchor],
        margin=0.07,
        use_max=True,
    )


def test_max_anchor_blocks_same_language_negative_that_mean_anchor_would_leak(
    tmp_path: Path,
) -> None:
    """Kills mean_a regression on NEG-ES-2 geometry without triggering topic exclusion."""

    class _LangConeSkewEmbedder:
        @property
        def metadata(self) -> EmbeddingMetadata:
            return EmbeddingMetadata(MODEL_NAME, "lang-cone-skew", 6)

        @staticmethod
        def _v(vals: list[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=np.float32)
            return arr / np.linalg.norm(arr)

        def embed_query(self, text: str) -> np.ndarray:
            low = text.casefold()
            if "almorc" in low:
                # cos(q, es_a)=0.793 vs cos(q, en_pt_a)=0.766 (gap=+0.027 < 0.065),
                # so NO anchor is excluded as on-topic; cos(q, doc)=0.858.
                return self._v([0.88, 0.16, 0.0, 0.0, 0.0, 0.45])
            if "francia" in low or "rectáng" in low or "agua" in low:
                # Spanish anchors share axis [1] with Spanish docs -> cos(es_a, doc)=0.840
                # (lift_max = 0.858 - 0.840 = +0.018 < 0.07 -> rejected!).
                return self._v([0.84, 0.34, 0.0, 0.0, 0.42, 0.0])
            # EN/PT anchors lack axis [1] -> cos(en_pt_a, doc)=0.713, dragging mean_a to 0.774
            # so lift_mean = 0.851 - 0.774 = +0.077 (>= 0.07, false positive!)
            # while lift_max = 0.851 - 0.895 = -0.044 (< 0.07, cleanly rejected!),
            # with query-anchor gap < 0.065 so no anchor is excluded as on-topic.
            return self._v([0.81, 0.0, 0.52, 0.0, 0.0, 0.27])

        def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
            return [self._v([0.88, 0.46, 0.0, 0.11, 0.0, 0.0]) for _ in texts]

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    _seed_proposed_node(model, "Prefiere respuestas breves y directas.")
    assembler = ContextAssembler(model, store, embedder=_LangConeSkewEmbedder())
    res = assembler.assemble("Hoy almorcé con mis amigos del colegio", store.create_session())
    assert res["insight"] is None
