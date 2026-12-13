"""Permanent regression gates for Companion Memory Wave 1 R2 contracts."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from tests.suites.integration.test_context import SemanticTestEmbedder
from tests.suites.integration.test_research import SemanticEmbedder
from therapy.data import DataSovereignty
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge import distill
from therapy.knowledge.context import ContextAssembler, ContextBudget, TurnContext
from therapy.knowledge.insight import InsightService, deferred_insight_delivery
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.voice import floor


def _make_lunch_fixture(
    root: Path,
) -> tuple[MemoryStore, UserModel, str, int, InsightService, ContextAssembler]:
    store = MemoryStore(root)
    model = UserModel(root)
    session = store.create_session()
    claim: int | None = None
    for sid in ("e1", "e1", "e2"):
        claim = model.upsert_node("pattern", "Skips lunch", session_id=sid)
    assert claim is not None
    assert model.propose(claim)
    insights = InsightService(model)
    assembler = ContextAssembler(
        model, store, embedder=SemanticTestEmbedder(), insight_service=insights
    )
    return store, model, session, claim, insights, assembler


def test_http_answer_omitting_reflection_stays_unconfirmable_and_deferred_stays_read_only(
    tmp_path: Path,
) -> None:
    """R2 #1 & #12: deferred recall writes nothing; unspoken reflection stays queued/unconfirmable."""
    d_ro = tmp_path / "readonly"
    d_ro.mkdir()
    store_ro, _model_ro, sid_ro, _claim_ro, insights_ro, assembler_ro = (
        _make_lunch_fixture(d_ro)
    )
    assert insights_ro.list() == []
    with deferred_insight_delivery(
        expected_generation=store_ro.transcript_generation()
    ):
        assembler_ro.assemble("lunch", sid_ro, require_stored_session=True)
    assert insights_ro.list() == []

    d_unspoken = tmp_path / "unspoken"
    d_unspoken.mkdir()
    store, model, sid, claim, insights, assembler = _make_lunch_fixture(d_unspoken)

    class _PlainResponder:
        async def respond(
            self, text: str, context: TurnContext, **_kwargs: object
        ) -> str:
            del context
            return "What would you like for lunch?" if text == "lunch" else "OK."

    service = TextTurnService(
        store=store, model=model, context=assembler, responder=_PlainResponder()
    )

    async def talk() -> tuple[str, str, str, str]:
        one = await service.turn("lunch", "en", session_id=sid)
        first_state = insights.list()[0]["state"]
        two = await service.turn("Yes", "en", session_id=sid)
        node = model.get_node(claim)
        assert node is not None
        return one.reply, first_state, two.reply, node["status"]

    assert asyncio.run(talk()) == (
        "What would you like for lunch?",
        "queued",
        "OK.",
        "proposed",
    )


def test_conversational_confirmation_is_one_generation_fenced_commit(
    tmp_path: Path,
) -> None:
    """R2 #2: claim update, evidence, and queue receipt commit in one transaction."""
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    node: int | None = None
    for src in ("one", "one", "two"):
        node = data.model.upsert_node("pattern", "Enjoys music", session_id=src)
    assert node is not None
    assert data.model.propose(node)
    svc = InsightService(data.model)
    delivered = svc.next_for_topic("music", sid, require_stored_session=True)
    assert delivered is not None

    traces: list[list[str]] = []

    def observe(
        orig: Callable[[], AbstractContextManager[sqlite3.Connection]],
    ) -> Callable[[], AbstractContextManager[sqlite3.Connection]]:
        @contextmanager
        def wrapper() -> Generator[sqlite3.Connection, None, None]:
            with orig() as conn:
                calls: list[str] = []
                traces.append(calls)
                conn.set_trace_callback(calls.append)
                try:
                    yield conn
                finally:
                    conn.set_trace_callback(None)

        return wrapper

    with (
        patch.object(svc, "_connect", observe(svc._connect)),  # pyright: ignore[reportPrivateUsage]
        patch.object(data.model, "_connect", observe(data.model._connect)),  # pyright: ignore[reportPrivateUsage]
    ):
        result = svc.commit_resolution(
            delivered["insight_id"],
            "confirmed",
            sid,
            expected_generation=data.store.transcript_generation(),
        )
    assert result is not None
    assert result["state"] == "confirmed"
    claim_tx = [c for c in traces if any("update nodes set status" in s.lower() for s in c)]
    queue_tx = [
        c for c in traces if any("update pending_insights set state" in s.lower() for s in c)
    ]
    assert len(claim_tx) == 1
    assert len(queue_tx) == 1
    assert claim_tx[0] is queue_tx[0]


def test_restore_preserves_artifact_states_optional_key_and_archive_row_count(
    tmp_path: Path,
) -> None:
    """R2 #3, #9, #14: artifact states round-trip, optional key activates, counts exclude target-only rows."""
    # 1. Suppressed summary and pending graduation both survive export + restore.
    d1 = tmp_path / "roundtrip"
    d1.mkdir()
    data = DataSovereignty(d1)
    s_sup = data.store.create_session()
    data.store.add_turn(s_sup, "user", "text", "en", "I like chess.")
    data.store.end_session(s_sup, "User likes chess.")
    data.model.add_boundary("never_store", "chess")
    assert data.store.artifact_states(s_sup)["summary"]["status"] == "suppressed"

    s_grad = data.store.create_session()
    data.store.add_turn(s_grad, "user", "text", "en", "I took a walk.")
    data.store.end_session(s_grad, "A walk in the park.")
    data.model.apply_distillation(
        session_id=s_grad,
        extractor_version=distill.EXTRACTOR_VERSION,
        candidates=[],
        inbox_ids=[],
    )
    assert s_grad in data.store.sessions_needing_artifact_retry()

    snap = data.export_snapshot()
    data.restore_snapshot(snap)
    data.model.remove_boundary("never_store", "chess")
    assert data.store.artifact_states(s_sup).get("summary", {}).get("status") == "suppressed"
    assert s_sup not in data.store.sessions_needing_artifact_retry()
    assert s_grad in data.store.sessions_needing_artifact_retry()

    # 2. Archive without tombstone.key activates the same live key used for preserved tombstones.
    d2 = tmp_path / "optkey"
    d2.mkdir()
    data2 = DataSovereignty(d2)
    data2.model.add_boundary("never_store", "chess")
    snap2 = data2.export_snapshot()
    raw_files = cast(list[object], snap2["files"])
    snap2["files"] = [
        f
        for f in raw_files
        if isinstance(f, dict)
        and cast(dict[str, object], f).get("path") != "tombstone.key"
    ]
    nid = data2.model.add_user_statement("goal", "Grow flowers")
    assert nid is not None
    assert data2.model.delete_node(nid)
    original_digest = data2.model.digest("consistency-check")
    data2.restore_snapshot(snap2)
    assert data2.model.digest("consistency-check") == original_digest

    # 3. rows_restored reports retained archive rows, excluding target-only preserved rules.
    src = DataSovereignty(tmp_path / "src_count")
    src_snap = src.export_snapshot()
    tables_map = cast(dict[str, list[object]], src_snap["tables"])
    n_archive = sum(len(rows) for rows in tables_map.values())
    dst = DataSovereignty(tmp_path / "dst_count")
    dst.model.add_boundary("never_store", "chess")
    outcome = dst.restore_snapshot(src_snap)
    assert outcome["rows_restored"] == n_archive


def test_finalizer_policy_after_floor_crash_safety_and_attempt_scoping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 #5 & #10: re-read policy after floor wait, survive post-close crash, scope attempts."""
    # 1. Policy re-read after floor release.
    d1 = tmp_path / "floor"
    d1.mkdir()
    data1 = DataSovereignty(d1)
    sid1 = data1.store.create_session()
    data1.store.add_turn(sid1, "user", "text", "en", "A walk in the park.")
    visited: list[str] = []
    release = asyncio.Event()
    orig_topics = data1.model.never_store_topics

    def spy_topics() -> list[str]:
        visited.append("read")
        release.set()
        return orig_topics()

    monkeypatch.setattr(data1.model, "never_store_topics", spy_topics)
    monkeypatch.setattr(finalizer, "_YIELD_POLL_S", 0.005)

    async def fake_summary(_turns: Sequence[Mapping[str, object]]) -> str:
        visited.append("dispatch")
        return "Walked."

    async def run_floor_check() -> None:
        receipt = floor.take()
        job = asyncio.create_task(
            finalizer.generate_session_artifacts(
                data1.store.session_turns(sid1),
                data1.model,
                sid1,
                summarize=fake_summary,
                skip_artifacts=frozenset({"recap", "title", "distill"}),
            )
        )
        try:
            await asyncio.wait_for(release.wait(), 2.0)
            visited.append("released")
        finally:
            floor.give_back(receipt)
        await job

    asyncio.run(run_floor_check())
    assert "read" in visited[visited.index("released") + 1 : visited.index("dispatch")]

    # 2. Failed recap survives crash immediately after end_session commits.
    d2 = tmp_path / "crash"
    d2.mkdir()
    data2 = DataSovereignty(d2)
    sid2 = data2.store.create_session()
    data2.store.add_turn(sid2, "user", "text", "en", "Planning my walk")
    orig_end = data2.store.end_session

    async def stub_artifacts(*_args: object, **_kwargs: object) -> object:
        return finalizer._SessionArtifacts(  # pyright: ignore[reportPrivateUsage]
            summary="A walk.",
            distillation=distill.DistillResult(run_id="fixture"),
            recap=None,
            title="Walk",
            recap_outcome="failed",
            distill_outcome="skipped",
        )

    def crash_after_close(*args: object, **kwargs: object) -> bool:
        assert orig_end(*args, **kwargs)  # type: ignore[arg-type]
        raise RuntimeError("interrupted after close")

    monkeypatch.setattr(finalizer, "generate_session_artifacts", stub_artifacts)
    monkeypatch.setattr(data2.store, "end_session", crash_after_close)
    asyncio.run(
        finalizer.finish_what_the_last_run_left(data2.store, user_model=data2.model)
    )
    assert sid2 in MemoryStore(d2).sessions_needing_artifact_retry()

    # 3. Attempt counts reset across extractor_version changes, and exhausted siblings are skipped.
    d3 = tmp_path / "attempts"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    sid3 = data3.store.create_session()
    data3.store.add_turn(sid3, "user", "text", "en", "I enjoy walking.")
    data3.store.end_session(sid3, "Walking.")
    for _ in range(3):
        data3.store.record_artifact_state(
            sid3, "distill", "failed", increment_attempts=True, extractor_version="older"
        )
    data3.store.record_artifact_state(
        sid3,
        "distill",
        "failed",
        increment_attempts=True,
        extractor_version=distill.EXTRACTOR_VERSION,
    )
    assert data3.store.artifact_states(sid3)["distill"]["attempts"] == 1
    assert sid3 in data3.store.sessions_needing_artifact_retry()


def test_edit_tx_fence_postcommit_unlink_retry_privacy_and_judge_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 #6, #7, #8, #11, #13: tx edit fence, unlink retry, stopwords/endpoints/budget, judge identity."""
    # 1. Owner edits validate inside an active transaction.
    d1 = tmp_path / "edit_tx"
    d1.mkdir()
    model1 = UserModel(d1)
    a = model1.add_user_statement("person", "Alex")
    b = model1.add_user_statement("person", "Sam")
    assert a is not None
    assert b is not None
    edge = model1.upsert_edge(a, b, "supports", statement="Friendly")
    assert edge is not None
    orig_validate = model1._validate_content  # pyright: ignore[reportPrivateUsage]
    in_tx: list[bool] = []

    def check_tx(statement: str, quotes: list[dict[str, object]]) -> str:
        with model1._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            in_tx.append(conn.in_transaction)
        return orig_validate(statement, quotes)  # type: ignore[arg-type]

    monkeypatch.setattr(model1, "_validate_content", check_tx)
    assert model1.edit_node(a, statement="Alex Smith")
    assert model1.edit_edge(edge, statement="Helps with walks")
    assert in_tx == [True, True]

    # 2. Transient unlink failure during never_store purge is swept on retry.
    d2 = tmp_path / "unlink_retry"
    d2.mkdir()
    model2 = UserModel(d2)
    kb2 = ResearchKB(d2, embedder=SemanticEmbedder())
    kb2.ingest("Chess guide", "Chess club", "Reading chess books.")
    artifact = next(
        p for p in (d2 / "research" / "sources").rglob("*") if p.is_file()
    )
    orig_unlink = Path.unlink
    failed_once: list[bool] = []

    def flaky_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == artifact and not failed_once:
            failed_once.append(True)
            raise OSError("transient unlink error")
        orig_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with pytest.raises(OSError, match="transient unlink error"):
        model2.add_boundary("never_store", "chess")
    model2.add_boundary("never_store", "chess")
    assert not artifact.exists()

    # 3. Stopwords ("the") do not trigger node-only private insight; rejected endpoint blocks edge insight.
    d3 = tmp_path / "privacy"
    d3.mkdir()
    model3 = UserModel(d3)
    piano: int | None = None
    for sid in ("1", "1", "2"):
        piano = model3.upsert_node("pattern", "I enjoy playing the piano", session_id=sid)
    assert piano is not None
    assert model3.propose(piano)
    model3.edit_node(piano, never_initiate=True)
    svc3 = InsightService(model3)
    assert svc3.next_for_topic("What is the weather?", "today") is None

    sam = model3.add_user_statement("person", "Friend Sam")
    assert sam is not None
    e_id: int | None = None
    for sid in ("3", "3", "4"):
        e_id = model3.upsert_edge(
            piano, sam, "supports", statement="Musical teamwork", session_id=sid
        )
    assert e_id is not None
    assert model3.propose_edge(e_id)
    assert model3.reject_node(piano)
    assert svc3.next_for_topic("Musical teamwork", "session") is None

    # 4. Opening context respects ContextBudget(max_nodes=1, max_edges=0).
    d4 = tmp_path / "opening_budget"
    d4.mkdir()
    data4 = DataSovereignty(d4)
    for kind in ("identity_fact", "preference", "goal", "thread"):
        data4.model.add_user_statement(kind, f"{kind} about planning")
    asm4 = ContextAssembler(
        data4.model,
        data4.store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_nodes=1, max_edges=0),
    )
    opening_graph = asm4.assemble("", "opening")["graph"]
    opening_count = sum(
        len(opening_graph[k])
        for k in ("identity", "preferences", "goals", "threads", "walk_nodes")
    )
    assert opening_count == 1

    # 5. Judge rejects negative prose and tracks evidence identity across same-count replacement.
    for bad in ("YES or NO", "Yes, unsupported", "Yes, I disagree", "Yes, insufficient evidence"):
        assert distill._parse_judge_verdict(bad) is False  # pyright: ignore[reportPrivateUsage]
    d5 = tmp_path / "judge_id"
    d5.mkdir()
    model5 = UserModel(d5)
    node5: int | None = None
    for sid in ("alpha", "beta", "gamma", "delta"):
        node5 = model5.upsert_node("pattern", "Plans walks", session_id=sid)
    assert node5 is not None

    async def replace_during_judge(
        _kind: object, claim: Mapping[str, object]
    ) -> bool:
        assert claim["n_auditable_occurrences"] == 4
        model5.delete_session_evidence("alpha")
        model5.upsert_node("pattern", "Plans walks", session_id="epsilon")
        return False

    asyncio.run(distill.graduate(model5, judger=replace_during_judge))
    assert model5.judgment_needed("node", node5) is True
