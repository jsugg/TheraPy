"""Permanent regression gates for Companion Memory Wave 1 R2 contracts."""

from __future__ import annotations

import asyncio
import gc
import sqlite3
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Literal, cast
from unittest.mock import patch

import pytest

from tests.suites.integration.test_context import SemanticTestEmbedder
from tests.suites.integration.test_research import SemanticEmbedder
from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge import distill
from therapy.knowledge.context import ContextAssembler, ContextBudget, TurnContext
from therapy.knowledge.insight import InsightService, deferred_insight_delivery
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.memory.store import RowDict
from therapy.voice import floor


@pytest.fixture(autouse=True)
def close_released_owner_connections() -> Generator[None, None, None]:
    """Each owner caches a SQLite connection per thread that only cyclic GC closes.

    These tests create dozens of owners each; collecting between tests keeps the file
    within the descriptor limit however rarely the interpreter runs a full collection.
    """
    yield
    gc.collect()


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


@pytest.mark.parametrize(
    ("statement", "topic", "lang", "reply", "yes", "surfaced"),
    [
        ("Skips lunch", "lunch", "en", "What would you like for lunch?", "Yes", False),
        (
            "Skips lunch",
            "lunch",
            "en",
            "I would never say that anyone skips lunch. Do you want a menu?",
            "Yes",
            False,
        ),
        (
            "Skips lunch",
            "lunch",
            "en",
            "It sounds like you often miss your bus. Is that right?",
            "Yes",
            False,
        ),
        (
            "Skips lunch",
            "lunch",
            "en",
            "It sounds like you never skip lunch. Is that right?",
            "Yes",
            False,
        ),
        ("Avoids crowded trains", "trains", "en", "Do you enjoy crowded trains?", "Yes", False),
        (
            "Avoids crowded trains",
            "trains",
            "en",
            "You often take crowded trains. Is that right?",
            "Yes",
            False,
        ),
        (
            "Piano",
            "Piano",
            "en",
            "The piano recital starts at six. Shall I check tickets?",
            "Yes",
            False,
        ),
        (
            "Skips lunch",
            "lunch",
            "en",
            "It sounds like you often miss your midday meal. Is that right?",
            "Yes",
            True,
        ),
        ("Evita trenes llenos", "trenes", "es", "¿Te gustan los trenes llenos?", "Sí", False),
        ("Evita trens lotados", "trens", "pt", "Você gosta de trens lotados?", "Sim", False),
        (
            "Skips lunch",
            "lunch",
            "es",
            "A menudo te saltas el almuerzo. ¿Te pasa eso?",
            "Sí",
            True,
        ),
        (
            "Skips lunch",
            "lunch",
            "pt",
            "Você costuma pular o almoço. É isso mesmo?",
            "Sim",
            True,
        ),
        ("Evita trenes llenos", "trenes", "es", "Evita trenes llenos. ¿Es correcto?", "Sí", True),
        ("Evita trens lotados", "trens", "pt", "Evita trens lotados. Isso está certo?", "Sim", True),
    ],
)
def test_r3_consent_polarity_paraphrase_and_intervening_turn_contracts(
    tmp_path: Path,
    statement: str,
    topic: str,
    lang: str,
    reply: str,
    yes: str,
    surfaced: bool,
) -> None:
    """R3 #1: polarity/denial/off-topic replies never confirm; genuine EN/ES/PT reflections do."""
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    claim: int | None = None
    for origin in ("one", "one", "two"):
        claim = data.model.upsert_node("pattern", statement, session_id=origin)
    assert claim is not None
    assert data.model.propose(claim)
    svc = InsightService(data.model)
    ctx = ContextAssembler(
        data.model, data.store, embedder=SemanticTestEmbedder(), insight_service=svc
    )

    class _Responder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            if text == topic:
                assert context["insight"] is not None
                return reply
            return "OK."

    service = TextTurnService(
        store=data.store, model=data.model, context=ctx, responder=_Responder()
    )

    async def run() -> tuple[str, str]:
        first = await service.turn(topic, lang, session_id=sid)
        assert first.reply == reply
        rows = svc.list()
        state = rows[0]["state"] if rows else "unsynced"
        await service.turn(yes, lang, session_id=sid)
        node = data.model.get_node(claim)
        assert node is not None
        return state, node["status"]

    actual = asyncio.run(run())
    assert actual == (("shown", "proposed") if surfaced else ("queued", "proposed"))


def test_r3_stale_consent_dismissal_sync_purge_and_private_topics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 #1B, #3, #4, #5, #6: intervening turn, cross-gen sync, dismissed edit, recall purge, private topics."""
    # 1. Intervening turn prevents a later Yes from confirming an earlier reflection.
    d1 = tmp_path / "intervening"
    d1.mkdir()
    store1, model1, sid1, claim1, _svc1, ctx1 = _make_lunch_fixture(d1)

    class _TopicSwitchResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            if text == "lunch":
                ins = context["insight"]
                assert ins is not None
                return ins["reflection"]
            if text == "Let's change the topic.":
                return "Would you like a weather forecast?"
            return "OK."

    turn_svc1 = TextTurnService(
        store=store1, model=model1, context=ctx1, responder=_TopicSwitchResponder()
    )

    async def talk_switch() -> None:
        for msg in ("lunch", "Let's change the topic.", "Yes"):
            assert (await turn_svc1.turn(msg, "en", session_id=sid1)).reply

    asyncio.run(talk_switch())
    node1 = model1.get_node(claim1)
    assert node1 is not None
    assert node1["status"] == "proposed"

    # 2. Dismissed proposal stays dismissed after toggling never_initiate on and off.
    d2 = tmp_path / "dismissed"
    d2.mkdir()
    store2, model2, sid2, claim2, svc2, ctx2 = _make_lunch_fixture(d2)
    assert svc2.sync_proposals() == 1
    assert svc2.dismiss(svc2.list()[0]["id"])
    model2.edit_node(claim2, never_initiate=True)
    model2.edit_node(claim2, never_initiate=False)
    seen_ids: list[str | None] = []

    class _RecordResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            ins = context.get("insight")
            seen_ids.append(ins["insight_id"] if ins else None)
            return ins["reflection"] if ins else "Okay."

    turn_svc2 = TextTurnService(
        store=store2, model=model2, context=ctx2, responder=_RecordResponder()
    )

    async def run_dismissed() -> None:
        for _ in range(2):
            await turn_svc2.turn("lunch", "en", session_id=sid2)

    asyncio.run(run_dismissed())
    assert seen_ids == [None, None]
    assert [row["state"] for row in svc2.list()] == ["dismissed"]

    # 3. Mid-recall alias purge removes reflection from returned prompt note.
    d3 = tmp_path / "alias_purge"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    sid3 = data3.store.create_session()
    claim3: int | None = None
    for origin in ("one", "one", "two"):
        claim3 = data3.model.upsert_node("pattern", "Skips lunch", session_id=origin)
    assert claim3 is not None
    assert data3.model.propose(claim3)
    with sqlite3.connect(data3.db_path) as db:
        db.execute(
            "INSERT INTO node_aliases (node_id, alias, alias_key, created_at) "
            "VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
            (claim3, "cobalt", "cobalt"),
        )
    ctx3 = ContextAssembler(
        data3.model,
        data3.store,
        embedder=SemanticTestEmbedder(),
        insight_service=InsightService(data3.model),
    )

    def purge_during_research(*_args: object, **_kwargs: object) -> str:
        data3.model.add_boundary("never_store", "cobalt")
        return ""

    monkeypatch.setattr(ctx3.research, "grounding_context", purge_during_research)
    with deferred_insight_delivery(data3.store.transcript_generation()):
        shaped = ctx3.assemble("lunch", sid3, require_stored_session=True)
    assert data3.model.get_node(claim3) is None
    assert "Skips lunch" not in (shaped["note"] or "")

    # 4. Generic EN/ES/PT verbs do not initiate node-only private topics.
    for idx, (topic, stmt) in enumerate(
        [
            ("Should we talk about the weather?", "I want to talk about my piano lessons"),
            ("¿Podemos hablar del clima?", "Podemos hablar de mi familia"),
            ("Quero falar do tempo", "Quero falar do meu divórcio"),
        ]
    ):
        dp = tmp_path / f"private_{idx}"
        dp.mkdir()
        data_p = DataSovereignty(dp)
        sid_p = data_p.store.create_session()
        cid_p: int | None = None
        for origin in ("one", "one", "two"):
            cid_p = data_p.model.upsert_node("pattern", stmt, session_id=origin)
        assert cid_p is not None
        assert data_p.model.propose(cid_p)
        data_p.model.edit_node(cid_p, never_initiate=True)
        assert InsightService(data_p.model).next_for_topic(topic, sid_p) is None

    # 5. In-flight endpoint rejection blocks edge delivery and confirmation.
    d5 = tmp_path / "inflight_edge"
    d5.mkdir()
    data5 = DataSovereignty(d5)
    sid5 = data5.store.create_session()
    a5: int | None = None
    for origin in ("1", "1", "2"):
        a5 = data5.model.upsert_node("person", "Alice", session_id=origin)
    assert a5 is not None
    assert data5.model.propose(a5)
    b5 = data5.model.add_user_statement("person", "Ben")
    assert b5 is not None
    edge5: int | None = None
    for origin in ("1", "1", "2"):
        edge5 = data5.model.upsert_edge(
            a5, b5, "supports", statement="Musical teamwork", session_id=origin
        )
    assert edge5 is not None
    assert data5.model.propose_edge(edge5)
    svc5 = InsightService(data5.model)
    assert svc5.sync_proposals() == 2
    assert svc5.dismiss(next(r["id"] for r in svc5.list() if r["claim_kind"] == "node"))
    ctx5 = ContextAssembler(
        data5.model, data5.store, insight_service=svc5, embedder=SemanticTestEmbedder()
    )

    class _RejectEndpointResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            if text == "Musical teamwork":
                selected = context["insight"]
                assert selected is not None
                assert selected["claim_kind"] == "edge"
                assert data5.model.reject_node(a5)
                return selected["reflection"]
            return "OK."

    turn_svc5 = TextTurnService(
        store=data5.store,
        model=data5.model,
        context=ctx5,
        responder=_RejectEndpointResponder(),
    )

    async def run_edge() -> tuple[str, str]:
        await turn_svc5.turn("Musical teamwork", "en", session_id=sid5)
        state = next(r["state"] for r in svc5.list() if r["claim_kind"] == "edge")
        await turn_svc5.turn("Yes", "en", session_id=sid5)
        edge_row = data5.model.get_edge(edge5)
        assert edge_row is not None
        return state, edge_row["status"]

    assert asyncio.run(run_edge()) == ("queued", "proposed")


def test_r3_research_pending_unlink_restore_accounting_and_upgrade_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 #7, #9, #10, #11, #13: active ingest safety, retired unlink retry, strict ledger, upgrade retry, counts."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # 1. Unrelated purge never deletes an in-flight research ingest artifact.
    d1 = tmp_path / "active_ingest"
    d1.mkdir()
    data1 = DataSovereignty(d1)
    kb1 = ResearchKB(d1, embedder=SemanticEmbedder())
    written = threading.Event()
    proceed = threading.Event()
    orig_write = kb1._write_artifact  # pyright: ignore[reportPrivateUsage]

    def pause_write(digest: str, filename: str, payload: bytes) -> Path:
        path = orig_write(digest, filename, payload)
        written.set()
        assert proceed.wait(10)
        return path

    monkeypatch.setattr(kb1, "_write_artifact", pause_write)
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(kb1.ingest, "Walking", "Parks", "Going walking in the park.")
        try:
            assert written.wait(10)
            data1.model.add_boundary("never_store", "chess")
        finally:
            proceed.set()
        fut.result(timeout=10)
    with sqlite3.connect(data1.db_path) as db:
        (rel_path,) = db.execute("SELECT artifact_path FROM research_documents").fetchone()
    assert (d1 / rel_path).is_file()
    assert data1.export_snapshot()["files"]

    # 2. Malformed artifact_states is rejected without reviving suppressed session.
    d2 = tmp_path / "strict_ledger"
    d2.mkdir()
    data2 = DataSovereignty(d2)
    sid2 = data2.store.create_session()
    data2.store.add_turn(sid2, "user", "text", "en", "I sometimes play chess.")
    data2.store.end_session(sid2, "Chess.")
    data2.model.add_boundary("never_store", "chess")
    data2.model.remove_boundary("never_store", "chess")
    snap2 = data2.export_snapshot()
    raw_states = cast(list[dict[str, object]], snap2["artifact_states"])
    raw_states[0]["attempts"] = "0"
    with pytest.raises(ValueError, match="artifact_states"):
        data2.restore_snapshot(snap2)
    assert sid2 not in data2.store.sessions_needing_artifact_retry()

    # 3. Exhausted old extractor version is eligible for retry on startup under current version.
    d3 = tmp_path / "upgrade_retry"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    sid3 = data3.store.create_session()
    data3.store.add_turn(sid3, "user", "text", "en", "I enjoy walking.")
    data3.store.end_session(sid3, "A walk.")
    for _ in range(3):
        data3.store.record_artifact_state(
            sid3, "distill", "failed", increment_attempts=True, extractor_version="earlier"
        )
    assert sid3 in data3.store.sessions_needing_artifact_retry()

    # 4. Positive judge decision refuses promotion if active evidence changed mid-judgment.
    d4 = tmp_path / "judge_pos"
    d4.mkdir()
    m4 = UserModel(d4)
    n4: int | None = None
    for origin in ("a", "b", "c", "d"):
        n4 = m4.upsert_node(
            "pattern",
            "Plans walks",
            session_id=origin,
            quotes=[{"text": f"old quote {origin}", "language": "en"}],
        )
    assert n4 is not None

    async def swap_positive(_kind: object, claim: Mapping[str, object]) -> bool:
        raw_quotes = cast(list[dict[str, object]], claim["quotes"])
        assert "replacement quote" not in [str(q["text"]) for q in raw_quotes]
        m4.delete_session_evidence("a")
        m4.upsert_node(
            "pattern",
            "Plans walks",
            session_id="e",
            quotes=[{"text": "replacement quote", "language": "en"}],
        )
        return True

    asyncio.run(distill.graduate(m4, judger=swap_positive))
    node4 = m4.get_node(n4)
    assert node4 is not None
    assert node4["status"] == "observation"
    assert m4.judgment_needed("node", n4) is True

    # 5. Restore accounting separates archive rows, filtered rows, preserved rows, and copied key.
    d5_src = tmp_path / "count_src"
    d5_dst = tmp_path / "count_dst"
    d5_src.mkdir()
    d5_dst.mkdir()
    src5 = DataSovereignty(d5_src)
    src5.model.add_user_statement("goal", "Play chess")
    src5.model.add_user_statement("goal", "Grow flowers")
    snap5 = src5.export_snapshot()
    snap5["files"] = [
        f
        for f in cast(list[dict[str, object]], snap5["files"])
        if f.get("path") != "tombstone.key"
    ]
    tables5 = cast(dict[str, list[object]], snap5["tables"])
    archived_rows = sum(len(rows) for rows in tables5.values())
    dst5 = DataSovereignty(d5_dst)
    dst5.model.add_boundary("never_store", "chess")
    out5 = dst5.restore_snapshot(snap5)
    assert out5["files_restored"] == 0
    assert out5["rows_preserved"] == 1
    assert int(out5["rows_restored"]) + int(out5["rows_filtered"]) == archived_rows


def test_r3_data_channel_deferred_delivery_and_chosen_recovery_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 #2, #7B, #8, #12: data-channel recall stays read-only, retired unlink retries, chosen recovery WAL."""
    import json

    from tests.suites.integration.test_voice_turn_pipeline import (
        _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
        _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit import test_data_operation_root_publication as roots
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.database import owner_key_directory
    from therapy.integrations.pipecat import pipeline
    from therapy.knowledge.schema import tombstone_digest

    # 1. Data-channel recall never marks an insight delivered before any reply exists.
    d1 = tmp_path / "dc_recall"
    d1.mkdir()
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(d1))
    data1 = DataSovereignty(d1)
    claim1: int | None = None
    for origin in ("one", "one", "two"):
        claim1 = data1.model.upsert_node("pattern", "Skips lunch", session_id=origin)
    assert claim1 is not None
    assert data1.model.propose(claim1)
    svc1 = InsightService(data1.model)
    assert svc1.sync_proposals() == 1
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)

    class _StopAtRecall(BaseException):
        pass

    observed_states: list[str] = []
    orig_assemble = ContextAssembler.assemble

    def stop_at_recall(
        self: ContextAssembler,
        topic: str,
        session_id: str,
        *,
        require_stored_session: bool = False,
    ) -> TurnContext:
        result = orig_assemble(
            self, topic, session_id, require_stored_session=require_stored_session
        )
        if topic == "lunch":
            assert result["insight"] is not None
            observed_states.append(svc1.list()[0]["state"])
            raise _StopAtRecall
        return result

    monkeypatch.setattr(ContextAssembler, "assemble", stop_at_recall)

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "user_text", "text": "lunch"}, "test-client")

    with finalizing_runner(5.0) as runner, pytest.raises(_StopAtRecall):
        _run_bot_with_delivery(monkeypatch, deliver, runner=runner)
    assert observed_states == ["queued"]
    monkeypatch.setattr(ContextAssembler, "assemble", orig_assemble)

    # 2. Failed unlink on a restored research artifact still retries after an intervening empty restore.
    src_r = DataSovereignty(tmp_path / "r_src")
    kb_r = ResearchKB(src_r.data_dir, embedder=SemanticEmbedder())
    kb_r.ingest("Chess guide", "Chess club", "Chess books.")
    dst_r = DataSovereignty(tmp_path / "r_dst")
    empty_r = dst_r.export_snapshot()
    dst_r.restore_snapshot(src_r.export_snapshot())
    with sqlite3.connect(dst_r.db_path) as db:
        (rel_art,) = db.execute(
            "SELECT artifact_path FROM research_documents"
        ).fetchone()
    artifact = dst_r.data_dir / rel_art
    assert artifact.exists()
    orig_unlink = Path.unlink
    failed_once: list[bool] = []

    def flaky_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == artifact and not failed_once:
            failed_once.append(True)
            raise OSError("transient")
        orig_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with pytest.raises(OSError, match="transient"):
        dst_r.model.add_boundary("never_store", "chess")
    dst_r.restore_snapshot(empty_r)
    dst_r.model.add_boundary("never_store", "chess")
    assert not artifact.exists()
    monkeypatch.setattr(Path, "unlink", orig_unlink)

    # 3. Chosen-file recovery preserves source tombstone key and deletions when archive omits tombstone.key.
    root_k = tmp_path / "chosen_key"
    data_k = DataSovereignty(root_k)
    archive_k = tmp_path / "chosen_key.json"
    snap_k = data_k.export_snapshot()
    snap_k["files"] = [
        f
        for f in cast(list[dict[str, object]], snap_k["files"])
        if f.get("path") != "tombstone.key"
    ]
    archive_k.write_text(json.dumps(snap_k))
    nk = data_k.model.add_user_statement("goal", "Grow flowers")
    assert nk is not None
    assert data_k.model.delete_node(nk)
    with sqlite3.connect(data_k.db_path) as db:
        before_tombs = set(db.execute("SELECT digest FROM tombstones"))
    assert before_tombs
    orig_digest = data_k.model.digest("key check")
    data_k.store.invalidate_connections()
    data_k.model.invalidate_connections()
    state_k = roots.unsuspend(root_k)
    ops_k = roots.ops.DataOperations(root_k)
    with roots.elected(root_k) as owner:
        ops_k.recover_owner(roots.chosen(root_k, owner, archive_k, state_k), owner)
    with sqlite3.connect(roots.database_path(root_k)) as db:
        after_tombs = set(db.execute("SELECT digest FROM tombstones"))
        key_bytes = (owner_key_directory(root_k, db) / "tombstone.key").read_bytes()
    assert before_tombs <= after_tombs
    assert tombstone_digest(key_bytes, "key check") == orig_digest

    # 4. Invalid chosen file never checkpoints or overwrites original before_settlement WAL.
    root_w = roots.enroll_source(tmp_path / "chosen_wal", "populated")
    roots.unsuspend(root_w)
    ops_w = roots.ops.DataOperations(root_w)
    bad_file = tmp_path / "bad_choice.json"
    bad_file.write_text("{}")
    bad_req = roots.pending_choice(root_w, bad_file)
    good_req = roots.pending_choice(root_w, roots.saved_file(tmp_path))
    with roots.child_process(roots.write_uncheckpointed_wal, root_w) as (worker, pipe):
        assert roots.receive(pipe) > 32
        roots.kill(worker)
    wal_path = Path(str(ops_w.db_path) + "-wal")
    wal_before = wal_path.read_bytes()
    with roots.elected(root_w) as owner:
        with pytest.raises(roots.ops.StateConflict):
            ops_w.recover_owner(bad_req, owner)
        result_w = ops_w.recover_owner(good_req, owner)
    assert isinstance(result_w, roots.ops.RootPublication)
    evidence_dir = roots.evidence_directory(result_w.preserved_root)
    manifest = json.loads((evidence_dir / "manifest.json").read_text())
    latest_wal = evidence_dir / manifest["before_settlement"]["directory"] / wal_path.name
    assert latest_wal.is_file()
    assert latest_wal.read_bytes() == wal_before


@pytest.mark.parametrize(
    ("statement", "topic", "lang", "reply", "yes", "heard"),
    [
        ("Skips lunch", "lunch", "en", "You skip breakfast and eat lunch every day. Is that right?", "Yes", False),
        ("Skips lunch", "lunch", "es", "Te saltas el desayuno y siempre comes el almuerzo. ¿Es correcto?", "Sí", False),
        ("Skips lunch", "lunch", "pt", "Você pula o café da manhã e sempre come o almoço. É isso mesmo?", "Sim", False),
        ("Likes morning walks", "walks", "en", "You don't like morning walks. Is that right?", "Yes", False),
        ("Never drinks coffee", "coffee", "en", "You always drink coffee. Is that right?", "Yes", False),
        ("Avoids crowded trains", "trains", "en", "Your brother avoids crowded trains. Is that right?", "Yes", False),
        ("Lunch", "lunch", "en", "Your lunch costs eight dollars. Is that right?", "Yes", False),
        ("Skips lunch", "lunch", "en", "You skip lunch. Did I understand you correctly?", "Yes", True),
        ("Skips lunch", "lunch", "es", "Sueles saltarte el almuerzo. ¿Lo entendí bien?", "Sí", True),
        ("Skips lunch", "lunch", "pt", "Você costuma pular o almoço. Entendi direito?", "Sim", True),
        ("Skips lunch", "lunch", "en", "You often skip lunch. Is that right? Would you like me to suggest a recipe?", "Yes", False),
    ],
)
def test_r4_clause_bound_consent_and_final_question(
    tmp_path: Path,
    statement: str,
    topic: str,
    lang: str,
    reply: str,
    yes: str,
    heard: bool,
) -> None:
    """R4 #1: clause-level grounding, third-person guard, negation symmetry, and final-question check."""
    test_r3_consent_polarity_paraphrase_and_intervening_turn_contracts(
        tmp_path, statement, topic, lang, reply, yes, heard
    )


def test_r4_legacy_receipt_research_purge_reingest_keys_ledger_and_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 #1B, #5, #6, #7, #8, #9, #12, #13: full regression coverage for R4 release findings."""
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.suites.unit import test_data_operation_root_publication as roots

    # 1. Legacy receipt without turn_id refuses Yes after unrelated stored assistant text.
    d1 = tmp_path / "legacy_receipt"
    d1.mkdir()
    store1, model1, sid1, claim1, svc1, ctx1 = _make_lunch_fixture(d1)
    uid1 = store1.add_turn(sid1, "user", "text", "en", "lunch")
    assert store1.commit_answer(sid1, uid1, "text", "en", "Would you like a menu?").inserted
    assert svc1.sync_proposals() == 1
    assert svc1.commit_delivery(svc1.list()[0]["id"], "pre-r4-receipt", sid1, require_stored_session=True)

    class _MenuReply:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text, context
            return "Here is the menu."

    turn_svc1 = TextTurnService(store=store1, model=model1, context=ctx1, responder=_MenuReply())
    asyncio.run(turn_svc1.turn("Yes", "en", session_id=sid1))
    n1 = model1.get_node(claim1)
    assert n1 is not None
    assert n1["status"] == "proposed"

    # 2. Mid-recall purge + rule removal still drops deleted node/reflection; research ref purge clears passage.
    d2 = tmp_path / "purge_remove"
    d2.mkdir()
    data2 = DataSovereignty(d2)
    sid2 = data2.store.create_session()
    claim2: int | None = None
    for idx, origin in enumerate(("one", "one", "two")):
        claim2 = data2.model.upsert_node(
            "pattern",
            "Skips lunch",
            session_id=origin,
            quotes=[{"text": f"The cobalt team {idx}", "language": "en"}],
        )
    assert claim2 is not None
    assert data2.model.propose(claim2)
    ctx2 = ContextAssembler(
        data2.model, data2.store, embedder=SemanticTestEmbedder(), insight_service=InsightService(data2.model)
    )

    def purge_and_remove(*_a: object, **_kw: object) -> str:
        data2.model.add_boundary("never_store", "cobalt")
        data2.model.remove_boundary("never_store", "cobalt")
        return ""

    monkeypatch.setattr(ctx2.research, "grounding_context", purge_and_remove)
    with deferred_insight_delivery(data2.store.transcript_generation()):
        out2 = ctx2.assemble("lunch", sid2, require_stored_session=True)
    assert data2.model.get_node(claim2) is None
    assert "Skips lunch" not in (out2["note"] or "")

    d2r = tmp_path / "purge_research"
    d2r.mkdir()
    data2r = DataSovereignty(d2r)
    sid2r = data2r.store.create_session()
    kb2r = ResearchKB(d2r, embedder=SemanticEmbedder())
    kb2r.ingest("Cobalt club", "Library", "Walking after work can help with sleep.")
    ctx2r = ContextAssembler(data2r.model, data2r.store, embedder=SemanticEmbedder())
    ctx2r.research = kb2r
    orig_ground = kb2r.grounding_context

    def purge_research(*a: object, **kw: object) -> str:
        selected = orig_ground(*a, **kw)  # type: ignore[arg-type]
        assert "Walking" in selected
        data2r.model.add_boundary("never_store", "Library")
        return selected

    monkeypatch.setattr(kb2r, "grounding_context", purge_research)
    with deferred_insight_delivery(data2r.store.transcript_generation()):
        out2r = ctx2r.assemble("Walking and sleep", sid2r, require_stored_session=True)
    assert not out2r["research"]

    # 3. Re-ingested research document with identical bytes gets its own path and survives retired unlink.
    d3 = tmp_path / "reingest_safe"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    kb3 = ResearchKB(d3, embedder=SemanticEmbedder())
    body = "Walk in the park."
    kb3.ingest("Cobalt club", "old reference", body)
    with sqlite3.connect(data3.db_path) as db:
        (old_rel,) = db.execute("SELECT artifact_path FROM research_documents").fetchone()
    old_path = d3 / old_rel
    orig_unlink = Path.unlink
    before_ev = threading.Event()
    go_ev = threading.Event()

    def pause_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == old_path:
            before_ev.set()
            assert go_ev.wait(10)
        orig_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", pause_unlink)
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(data3.model.add_boundary, "never_store", "cobalt")
        try:
            assert before_ev.wait(10)
            res3 = kb3.ingest("Walking club", "new reference", body)
            assert res3 > 0
        finally:
            go_ev.set()
        fut.result(timeout=10)
    monkeypatch.setattr(Path, "unlink", orig_unlink)
    with sqlite3.connect(data3.db_path) as db:
        [(title3, new_rel)] = db.execute(
            "SELECT source_title, artifact_path FROM research_documents"
        ).fetchall()
    assert title3 == "Walking club"
    assert (d3 / new_rel).is_file()
    assert data3.export_snapshot()["files"]

    # 4. Pre-opened UserModel resolves tombstone key against the active generation after restore.
    d4_tgt = tmp_path / "rot_tgt"
    d4_src = tmp_path / "rot_src"
    d4_tgt.mkdir()
    d4_src.mkdir()
    data4 = DataSovereignty(d4_tgt)
    long_lived = UserModel(d4_tgt)
    src4 = DataSovereignty(d4_src)
    n4 = src4.model.add_user_statement("goal", "Grow flowers")
    assert n4 is not None
    assert src4.model.delete_node(n4)
    data4.restore_snapshot(src4.export_snapshot())
    assert long_lived.upsert_node("goal", "Grow flowers", session_id="new") is None

    # 5. Duplicate (session_id, artifact) in archive artifact_states is rejected before activation.
    d5 = tmp_path / "dup_ledger"
    d5.mkdir()
    data5 = DataSovereignty(d5)
    sid5 = data5.store.create_session()
    data5.store.add_turn(sid5, "user", "text", "en", "I took a walk.")
    data5.store.end_session(sid5, "A summary.")
    data5.store.record_artifact_state(sid5, "distill", "suppressed")
    snap5 = data5.export_snapshot()
    raw5 = cast(list[dict[str, object]], snap5["artifact_states"])
    distill_row = next(x for x in raw5 if x["artifact"] == "distill")
    raw5.append(dict(distill_row, status="failed", attempts=0))
    gen5 = data5.store.transcript_generation()
    with pytest.raises(ValueError, match="duplicate"):
        data5.restore_snapshot(snap5)
    assert data5.store.transcript_generation() == gen5
    assert sid5 not in data5.store.sessions_needing_artifact_retry()

    # 6. Duplicate session PK in chosen file fails constraint validation before WAL backup.
    root6 = roots.enroll_source(tmp_path / "dup_wal", "populated")
    roots.unsuspend(root6)
    ops6 = roots.ops.DataOperations(root6)
    good_file6 = roots.saved_file(tmp_path)
    bad_snap6 = json.loads(good_file6.read_bytes())
    bad_snap6["tables"]["sessions"].append(dict(bad_snap6["tables"]["sessions"][0]))
    bad_file6 = tmp_path / "dup_session.json"
    bad_file6.write_text(json.dumps(bad_snap6))
    bad_req6 = roots.pending_choice(root6, bad_file6)
    good_req6 = roots.pending_choice(root6, good_file6)
    with roots.child_process(roots.write_uncheckpointed_wal, root6) as (worker6, pipe6):
        assert roots.receive(pipe6) > 32
        roots.kill(worker6)
    wal6 = Path(str(ops6.db_path) + "-wal")
    before6 = wal6.read_bytes()
    with roots.elected(root6) as owner6:
        with pytest.raises(roots.ops.StateConflict):
            ops6.recover_owner(bad_req6, owner6)
        res6 = ops6.recover_owner(good_req6, owner6)
    assert isinstance(res6, roots.ops.RootPublication)
    ev6 = roots.evidence_directory(res6.preserved_root)
    entry6 = json.loads((ev6 / "manifest.json").read_text())["before_settlement"]["directory"]
    assert (ev6 / entry6 / wal6.name).read_bytes() == before6

    # 7. Owner edge confirmation inside transaction rejects stale rejected endpoint.
    d7 = tmp_path / "owner_edge"
    d7.mkdir()
    data7 = DataSovereignty(d7)
    a7: int | None = None
    for origin in ("one", "one", "two"):
        a7 = data7.model.upsert_node("person", "Alice", session_id=origin)
    assert a7 is not None
    assert data7.model.propose(a7)
    b7 = data7.model.add_user_statement("person", "Ben")
    assert b7 is not None
    e7: int | None = None
    for origin in ("one", "one", "two"):
        e7 = data7.model.upsert_edge(a7, b7, "supports", statement="Musical teamwork", session_id=origin)
    assert e7 is not None
    assert data7.model.propose_edge(e7)
    svc7 = InsightService(data7.model)
    svc7.sync_proposals()
    eligible = svc7._claim_valid_for_insight_tx  # pyright: ignore[reportPrivateUsage]

    def reject_after_read(connection: sqlite3.Connection, kind: Literal["node", "edge"], claim_id: int) -> bool:
        assert eligible(connection, kind, claim_id)
        connection.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (a7,))
        return True

    monkeypatch.setattr(svc7, "_claim_valid_for_insight_tx", reject_after_read)
    assert svc7.resolve_claim("edge", e7, "confirmed") is False
    edge7_row = data7.model.get_edge(e7)
    assert edge7_row is not None
    assert edge7_row["status"] == "proposed"

    # 8. Generated suppression ledger rows are counted in rows_generated and excluded from rows_restored.
    d8_src = tmp_path / "gen_src"
    d8_dst = tmp_path / "gen_dst"
    d8_src.mkdir()
    d8_dst.mkdir()
    src8 = DataSovereignty(d8_src)
    s8 = src8.store.create_session()
    src8.store.add_turn(s8, "user", "text", "en", "Walking in the park.")
    src8.store.end_session(s8, "Chess club.")
    src8.store.record_artifact_state(s8, "summary", "succeeded")
    snap8 = src8.export_snapshot()
    dst8 = DataSovereignty(d8_dst)
    dst8.model.add_boundary("never_store", "chess")
    res8 = dst8.restore_snapshot(snap8)
    assert dst8.store.artifact_states(s8)["summary"]["status"] == "suppressed"
    tables8 = cast(dict[str, list[object]], snap8["tables"])
    retained8 = sum(len(rows) for rows in tables8.values()) - int(res8.get("rows_filtered", 0))
    assert res8.get("rows_generated") == 1
    assert res8["rows_restored"] == retained8


@pytest.mark.parametrize(
    ("claim", "topic", "lang", "reply", "answer"),
    [
        ("Skips lunch", "lunch", "en", "You skip lunch. Your appointment is on Friday. Is that right?", "Yes"),
        ("Skips lunch", "lunch", "es", "Sueles saltarte el almuerzo. Tu cita es el viernes. ¿Es correcto?", "Sí"),
        ("Skips lunch", "lunch", "pt", "Você costuma pular o almoço. Sua consulta é na sexta-feira. Entendi direito?", "Sim"),
        ("Avoids crowded trains", "trains", "en", "Sam avoids crowded trains. Is that right?", "Yes"),
        ("Likes morning walks", "walks", "en", "You cancelled your morning walks. Is that right?", "Yes"),
    ],
)
def test_r5_final_sentence_subject_and_predicate_consent(
    tmp_path: Path, claim: str, topic: str, lang: str, reply: str, answer: str
) -> None:
    """R5 #1: confirmation must bind to the immediately confirmed claim, subject, and predicate."""
    test_r3_consent_polarity_paraphrase_and_intervening_turn_contracts(
        tmp_path, claim, topic, lang, reply, answer, False
    )


def test_r5_legacy_opening_dispatch_parallel_upload_ctor_and_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 #1B, #5, #6, #7, #8, #12: legacy receipt, opening/dispatch purge, weekdays, parallel upload, ctor key, overflow WAL."""
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.suites.unit import test_data_operation_root_publication as roots

    # 1. Legacy receipt with zero stored assistant turns refuses Yes on an HTTP turn.
    d1 = tmp_path / "legacy_empty"
    d1.mkdir()
    store1, model1, sid1, claim1, svc1, ctx1 = _make_lunch_fixture(d1)
    assert svc1.sync_proposals() == 1
    assert svc1.commit_delivery(svc1.list()[0]["id"], "older-receipt", sid1, require_stored_session=True)

    class _OkReply:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text, context
            return "Okay."

    asyncio.run(
        TextTurnService(store=store1, model=model1, context=ctx1, responder=_OkReply()).turn(
            "Yes", "en", session_id=sid1
        )
    )
    n1 = model1.get_node(claim1)
    assert n1 is not None
    assert n1["status"] == "proposed"

    # 2. Weekday words in EN/ES/PT never initiate private claims.
    for idx, (topic, stmt) in enumerate(
        [
            ("Will it rain on Monday?", "My divorce hearing is on Monday"),
            ("¿Va a llover el lunes?", "Mi divorcio se decide el lunes"),
            ("Vai chover na segunda-feira?", "Meu divórcio será na segunda-feira"),
        ]
    ):
        dw = tmp_path / f"weekday_{idx}"
        dw.mkdir()
        data_w = DataSovereignty(dw)
        sid_w = data_w.store.create_session()
        cid_w: int | None = None
        for origin in ("one", "one", "two"):
            cid_w = data_w.model.upsert_node("pattern", stmt, session_id=origin)
        assert cid_w is not None
        assert data_w.model.propose(cid_w)
        data_w.model.edit_node(cid_w, never_initiate=True)
        assert InsightService(data_w.model).next_for_topic(topic, sid_w) is None

    # 3. Empty-topic opening recall drops a goal purged mid-read.
    d3 = tmp_path / "opening_purge"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    sid3 = data3.store.create_session()
    goal3 = data3.model.add_user_statement("goal", "Visit the cobalt garden")
    assert goal3 is not None
    ctx3 = ContextAssembler(data3.model, data3.store, embedder=SemanticTestEmbedder())
    orig_asm = data3.model.assemble_context

    def purge_after_read(*args: object, **kwargs: object) -> object:
        old = orig_asm(*args, **kwargs)  # type: ignore[arg-type]
        data3.model.add_boundary("never_store", "cobalt")
        return old

    monkeypatch.setattr(data3.model, "assemble_context", purge_after_read)
    with deferred_insight_delivery(data3.store.transcript_generation()):
        out3 = ctx3.assemble("", sid3)
    assert data3.model.get_node(goal3) is None
    assert "cobalt" not in (out3["note"] or "").casefold()

    # 4. Two identical parallel uploads leave zero unreferenced source files after purge.
    d4 = tmp_path / "parallel_upload"
    d4.mkdir()
    data4 = DataSovereignty(d4)
    kb4 = ResearchKB(d4, embedder=SemanticEmbedder())
    orig_write4 = kb4._write_artifact  # pyright: ignore[reportPrivateUsage]
    barrier4 = threading.Barrier(2)

    def sync_write(digest: str, filename: str, payload: bytes) -> Path:
        p = orig_write4(digest, filename, payload)
        barrier4.wait(timeout=15)
        return p

    monkeypatch.setattr(kb4, "_write_artifact", sync_write)
    with ThreadPoolExecutor(2) as pool:
        futs = [
            pool.submit(kb4.ingest, "Cobalt log", "Sample", "Walk in the park.")
            for _ in range(2)
        ]
        for f in futs:
            f.result(timeout=20)
    data4.model.add_boundary("never_store", "cobalt")
    remaining_files = [p for p in kb4.artifact_dir.rglob("*") if p.is_file()]
    assert remaining_files == []

    # 5. UserModel constructed across a restore never pairs old key with new generation.
    d5_tgt = tmp_path / "ctor_tgt"
    d5_src = tmp_path / "ctor_src"
    d5_tgt.mkdir()
    d5_src.mkdir()
    tgt5 = DataSovereignty(d5_tgt)
    src5 = DataSovereignty(d5_src)
    g5 = src5.model.add_user_statement("goal", "Grow flowers")
    assert g5 is not None
    assert src5.model.delete_node(g5)
    snap5 = src5.export_snapshot()
    from therapy.knowledge import user_model as user_model_module

    migrate5 = user_model_module.migrate_database
    sampled5 = threading.Event()
    resume5 = threading.Event()

    def pause_ctor_after_migration(path: Path) -> Path | None:
        backup = migrate5(path)
        if threading.current_thread().name.startswith("ctor-race"):
            sampled5.set()
            assert resume5.wait(15)
        return backup

    with monkeypatch.context() as patch:
        patch.setattr(user_model_module, "migrate_database", pause_ctor_after_migration)
        with ThreadPoolExecutor(1, thread_name_prefix="ctor-race") as pool:
            fut5 = pool.submit(UserModel, d5_tgt)
            try:
                assert sampled5.wait(15)
                assert not (d5_tgt / "tombstone.key").exists()
                tgt5.restore_snapshot(snap5)
            finally:
                resume5.set()
            opened5 = fut5.result(timeout=15)
    assert opened5.upsert_node("goal", "Grow flowers", session_id="new") is None

    # 6. Overflowing artifact_states.attempts fails preflight before WAL backup.
    root6 = roots.enroll_source(tmp_path / "overflow_wal", "populated")
    roots.unsuspend(root6)
    ops6 = roots.ops.DataOperations(root6)
    good_file6 = roots.saved_file(tmp_path)
    bad_snap6 = json.loads(good_file6.read_bytes())
    s6 = bad_snap6["tables"]["sessions"][0]["id"]
    bad_snap6["artifact_states"] = [
        {
            "session_id": s6,
            "artifact": "summary",
            "status": "failed",
            "attempts": 2**63,
            "extractor_version": "",
            "updated_at": "2026-10-10",
        }
    ]
    bad_file6 = tmp_path / "overflow_ledger.json"
    bad_file6.write_text(json.dumps(bad_snap6))
    bad_req6 = roots.pending_choice(root6, bad_file6)
    good_req6 = roots.pending_choice(root6, good_file6)
    with roots.child_process(roots.write_uncheckpointed_wal, root6) as (w6, p6):
        assert roots.receive(p6) > 32
        roots.kill(w6)
    wal6 = Path(str(ops6.db_path) + "-wal")
    before6 = wal6.read_bytes()
    with roots.elected(root6) as owner6:
        with pytest.raises(roots.ops.StateConflict):
            ops6.recover_owner(bad_req6, owner6)
        res6 = ops6.recover_owner(good_req6, owner6)
    assert isinstance(res6, roots.ops.RootPublication)
    ev6 = roots.evidence_directory(res6.preserved_root)
    entry6 = json.loads((ev6 / "manifest.json").read_text())["before_settlement"]["directory"]
    assert (ev6 / entry6 / wal6.name).read_bytes() == before6


@pytest.mark.parametrize(
    ("claim", "topic", "lang", "reply", "answer", "heard"),
    [
        (
            "Skips lunch",
            "lunch",
            "en",
            "I have noticed this across 2 conversations: Skips lunch Does that feel accurate to you? Your appointment is on Friday. Is that right?",
            "Yes",
            False,
        ),
        ("Skips lunch", "lunch", "en", "You skip lunch. Is your appointment on Friday, is that right?", "Yes", False),
        ("Skips lunch", "lunch", "en", "You skip lunch, and your appointment is on Friday, is that right?", "Yes", False),
        ("Skips lunch", "lunch", "en", "You skip lunch; your appointment is on Friday, is that right?", "Yes", False),
        ("Skips lunch", "lunch", "en", "I notice Sam skips lunch. Is that right?", "Yes", False),
        ("Skips lunch", "lunch", "es", "Noto que Carlos se salta el almuerzo. ¿Es correcto?", "Sí", False),
        ("Skips lunch", "lunch", "pt", "Notei que Ana pula o almoço. Entendi direito?", "Sim", False),
        ("Skips lunch", "lunch", "en", "Normally you skip lunch. Is that right?", "Yes", True),
        ("Skips lunch", "lunch", "es", "Normalmente te saltas el almuerzo. ¿Es correcto?", "Sí", True),
        ("Skips lunch", "lunch", "pt", "Normalmente você pula o almoço. Entendi direito?", "Sim", True),
        (
            "Skips lunch",
            "lunch",
            "en",
            "I have noticed this across 2 conversations: Skips lunch Does that feel accurate to you?",
            "Yes",
            True,
        ),
    ],
)
def test_r6_consent_canonical_compound_named_and_adverbial_controls(
    tmp_path: Path,
    claim: str,
    topic: str,
    lang: str,
    reply: str,
    answer: str,
    heard: bool,
) -> None:
    """R6 #1: canonical trailing-question, compound final question, mid-clause proper names, and adverbial controls."""
    test_r3_consent_polarity_paraphrase_and_intervening_turn_contracts(
        tmp_path, claim, topic, lang, reply, answer, heard
    )


def test_r6_legacy_adjacency_handoff_private_location_and_forced_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6 #1B, #5, #6, #7: legacy adjacency, HTTP dispatch/retry purge, city-only privacy + controls, concurrent forced import."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from therapy import extensions
    from therapy.extensions import WorkerPolicy

    # 1. Legacy receipt respects user-turn adjacency (both intervening and directly preceding).
    for intervening in (False, True):
        dl = tmp_path / f"legacy_{intervening}"
        dl.mkdir()
        store_l, model_l, sid_l, claim_l, svc_l, _ctx_l = _make_lunch_fixture(dl)
        assert svc_l.sync_proposals() == 1
        uid_l = store_l.add_turn(sid_l, "user", "text", "en", "lunch")
        rec_l = svc_l.list()[0]
        ans_l = store_l.commit_answer(
            sid_l,
            uid_l,
            "text",
            "en",
            "I have noticed this across 2 conversations: Skips lunch Does that feel accurate to you?",
        )
        assert ans_l.inserted
        assert svc_l.commit_delivery(rec_l["id"], "legacy", sid_l, require_stored_session=True)
        if intervening:
            store_l.add_turn(sid_l, "user", "text", "en", "Can we change the subject?")
            # Pre-persistence check must also reject intervening user turn.
            assert svc_l.resolve_conversational(sid_l, "Not now") is None
        store_l.add_turn(sid_l, "user", "text", "en", "Not now")
        svc_l.resolve_conversational(sid_l, "Not now")
        node_l = model_l.get_node(claim_l)
        assert node_l is not None
        assert node_l["status"] == "proposed"
        assert svc_l.list()[0]["state"] == ("shown" if intervening else "snoozed")

    # 2. Direct HTTP dispatch drops recalled memory when owner purges during get_conversation_style().
    dd = tmp_path / "direct_style_purge"
    dd.mkdir()
    data_d = DataSovereignty(dd)
    sid_d = data_d.store.create_session()
    claim_d: int | None = None
    for idx, origin in enumerate(("one", "one", "two")):
        claim_d = data_d.model.upsert_node(
            "pattern",
            "Skips lunch",
            session_id=origin,
            quotes=[{"text": f"Cobalt team {idx}", "language": "en"}],
        )
    assert claim_d is not None
    assert data_d.model.propose(claim_d)
    ctx_d = ContextAssembler(
        data_d.model, data_d.store, embedder=SemanticTestEmbedder(), insight_service=InsightService(data_d.model)
    )
    orig_style = data_d.store.get_conversation_style
    seen_direct: list[str | None] = []

    def purge_during_style() -> str:
        res = orig_style()
        data_d.model.add_boundary("never_store", "cobalt")
        return res

    class _CaptureReply:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            seen_direct.append(context["note"])
            return "Okay."

    monkeypatch.setattr(data_d.store, "get_conversation_style", purge_during_style)
    asyncio.run(
        TextTurnService(store=data_d.store, model=data_d.model, context=ctx_d, responder=_CaptureReply()).turn(
            "lunch", "en", session_id=sid_d
        )
    )
    assert len(seen_direct) == 1
    assert "Skips lunch" not in (seen_direct[0] or "")

    # 3. Qualified HTTP retry re-checks owner revision before attempt 2.
    dq = tmp_path / "qualified_retry_purge"
    dq.mkdir()
    data_q = DataSovereignty(dq)
    sid_q = data_q.store.create_session()
    claim_q: int | None = None
    for idx, origin in enumerate(("one", "one", "two")):
        claim_q = data_q.model.upsert_node(
            "pattern",
            "Skips lunch",
            session_id=origin,
            quotes=[{"text": f"Cobalt team {idx}", "language": "en"}],
        )
    assert claim_q is not None
    assert data_q.model.propose(claim_q)
    ctx_q = ContextAssembler(
        data_q.model, data_q.store, embedder=SemanticTestEmbedder(), insight_service=InsightService(data_q.model)
    )
    seen_retry: list[str | None] = []

    async def qualify(draft: object) -> bool:
        if getattr(draft, "attempt", 0) == 1:
            data_q.model.add_boundary("never_store", "cobalt")
            return False
        return True

    class _RetryCapture:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            seen_retry.append(context["note"])
            return "Okay."

    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(qualify_reply=qualify),))
    asyncio.run(
        TextTurnService(store=data_q.store, model=data_q.model, context=ctx_q, responder=_RetryCapture()).turn(
            "lunch", "en", session_id=sid_q
        )
    )
    assert len(seen_retry) == 2
    assert "Skips lunch" in (seen_retry[0] or "")
    assert "Skips lunch" not in (seen_retry[1] or "")

    # 4. City-only weather queries omit private claims in EN/ES/PT, while explicit subject turns include them.
    location_cases = [
        ("What's the weather in Boston?", "I want to talk about my divorce", "My divorce hearing is in Boston"),
        ("¿Qué tiempo hace en Madrid?", "Quiero hablar de mi divorcio", "Mi divorcio se decide en Madrid"),
        ("Vai chover em Lisboa?", "Estou pensando no meu divórcio", "Meu divórcio será em Lisboa"),
    ]
    for idx, (weather_q, explicit_q, stmt) in enumerate(location_cases):
        dp = tmp_path / f"private_loc_{idx}"
        dp.mkdir()
        data_p = DataSovereignty(dp)
        sid_p = data_p.store.create_session()
        cid_p = data_p.model.add_user_statement("pattern", stmt)
        assert cid_p is not None
        data_p.model.edit_node(cid_p, never_initiate=True)
        ctx_p = ContextAssembler(data_p.model, data_p.store, embedder=SemanticTestEmbedder())
        weather_out = ctx_p.assemble(weather_q, sid_p)
        assert stmt not in (weather_out["note"] or "")
        explicit_out = ctx_p.assemble(explicit_q, sid_p)
        assert stmt in (explicit_out["note"] or "")

    # 5. Concurrent forced research imports of identical bytes keep one artifact and purge cleanly.
    df = tmp_path / "forced_import"
    df.mkdir()
    data_f = DataSovereignty(df)
    kb_f = ResearchKB(df, embedder=SemanticEmbedder())
    barrier_f = threading.Barrier(2)
    orig_write_f = kb_f._write_artifact  # pyright: ignore[reportPrivateUsage]

    def sync_write_f(digest: str, filename: str, payload: bytes) -> Path:
        p = orig_write_f(digest, filename, payload)
        barrier_f.wait(timeout=15)
        return p

    monkeypatch.setattr(kb_f, "_write_artifact", sync_write_f)
    source_bytes = b"Walking in the park was pleasant."

    def do_force_upload(_: int) -> int:
        res = kb_f.ingest_bytes(
            source_bytes, "garden.txt", "text/plain", source_title="Cobalt journal", force=True
        )
        return int(res["document_id"])

    with ThreadPoolExecutor(2) as pool:
        doc_ids = list(pool.map(do_force_upload, range(2)))
    assert doc_ids[0] == doc_ids[1]
    data_f.model.add_boundary("never_store", "cobalt")
    assert kb_f.documents() == []
    kept_copies = [
        p for p in kb_f.artifact_dir.rglob("*") if p.is_file() and p.read_bytes() == source_bytes
    ]
    assert kept_copies == []


@pytest.mark.parametrize(
    ("claim", "topic", "lang", "reply", "answer", "heard"),
    [
        ("Skips lunch", "lunch", "en", "I notice she skips lunch. Is that right?", "Yes", False),
        ("Skips lunch", "lunch", "es", "Noto que ella se salta el almuerzo. ¿Es correcto?", "Sí", False),
        ("Skips lunch", "lunch", "pt", "Notei que ela pula o almoço. Entendi direito?", "Sim", False),
        ("Skips lunch", "lunch", "es", "Noto que él se salta el almuerzo. ¿Es correcto?", "Sí", False),
        ("Skips lunch", "lunch", "en", "I notice you skip lunch. Is that right?", "Yes", True),
        ("Skips lunch", "lunch", "en", "You skip lunch or dinner. Is that right?", "Yes", False),
        (
            "Skips lunch",
            "lunch",
            "en",
            "We can talk tomorrow. You skip lunch. Did I get that right about when you want to talk?",
            "Yes",
            False,
        ),
        (
            "Enjoys painting and pottery",
            "pottery",
            "en",
            "You enjoy painting and pottery. Is that right?",
            "Yes",
            True,
        ),
    ],
)
def test_r7_consent_pronouns_alternatives_coordination_and_confirmation_tags(
    tmp_path: Path,
    claim: str,
    topic: str,
    lang: str,
    reply: str,
    answer: str,
    heard: bool,
) -> None:
    """R7 #1 & P2 #1: mid-clause 3rd-person pronouns, disjunctions, substantive confirmation questions, and coordinated claims."""
    test_r3_consent_polarity_paraphrase_and_intervening_turn_contracts(
        tmp_path, claim, topic, lang, reply, answer, heard
    )


def test_r7_private_person_deleted_episode_index_refresh_ocr_and_forced_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7 #2, #4, #5, #6, P2 #2, P2 #3, P2 #5: person privacy + interest controls, deleted episode, index maintenance, OCR reindex, forced upload source."""
    import base64

    from therapy.knowledge import research

    # 1. Shared person name omits private recital in EN/ES/PT; explicit interest/recital raises it.
    private_cases = [
        ("en", "My piano recital is with Alex", "What book would Alex enjoy?", False),
        ("es", "Mi recital de piano es con Alex", "¿Qué libro le gustaría a Alex?", False),
        ("pt", "Meu recital de piano é com Alex", "Qual livro Alex gostaria de ler?", False),
        ("en", "My hobby is gardening", "I'm interested in gardening", True),
        ("es", "Mi afición es la jardinería", "Tengo interés en la jardinería", True),
        ("pt", "Meu passatempo é a jardinagem", "Tenho interesse em jardinagem", True),
        ("en", "My piano recital is with Alex", "Can we discuss my piano recital?", True),
        ("es", "Mi recital de piano es con Alex", "Quiero hablar de mi recital de piano", True),
        ("pt", "Meu recital de piano é com Alex", "Quero falar do meu recital de piano", True),
    ]
    for idx, (lang, claim_stmt, query, expect) in enumerate(private_cases):
        dp = tmp_path / f"r7_priv_{idx}"
        dp.mkdir()
        data_p = DataSovereignty(dp)
        sid_p = data_p.store.create_session()
        node_p = data_p.model.add_user_statement("pattern", claim_stmt)
        assert node_p is not None
        assert data_p.model.edit_node(node_p, never_initiate=True)
        ctx_p = ContextAssembler(data_p.model, data_p.store, embedder=SemanticTestEmbedder())
        note_p = ctx_p.assemble(query, sid_p)["note"] or ""
        assert (claim_stmt in note_p) == expect, (lang, query, note_p)

    # 2. Deleting an earlier session between recall and HTTP dispatch omits its summary.
    de = tmp_path / "r7_deleted_episode"
    de.mkdir()
    store_e, model_e, sid_e, _claim_e, _svc_e, ctx_e = _make_lunch_fixture(de)
    prior_e = store_e.create_session()
    summary_e = "Cobalt lunch in the park."
    store_e.add_turn(prior_e, "user", "text", "en", summary_e)
    store_e.end_session(prior_e, summary_e)
    orig_style_e = store_e.get_conversation_style
    notes_e: list[str] = []

    def delete_prior_during_style() -> str:
        style = orig_style_e()
        model_e.delete_session_evidence(prior_e, remove_derived=True)
        assert store_e.delete_session(prior_e, mode="remove_derived")
        return style

    class _EpResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            notes_e.append(context["note"] or "")
            return "Okay."

    monkeypatch.setattr(store_e, "get_conversation_style", delete_prior_during_style)
    asyncio.run(
        TextTurnService(store=store_e, model=model_e, context=ctx_e, responder=_EpResponder()).turn(
            "lunch", "en", session_id=sid_e
        )
    )
    assert store_e.session(prior_e) is None
    assert len(notes_e) == 1
    assert summary_e not in notes_e[0]

    # 3. Lazy research index rebuild on embedding revision change keeps unchanged user goals.
    di = tmp_path / "r7_index_refresh"
    di.mkdir()
    data_i = DataSovereignty(di)
    sid_i = data_i.store.create_session()
    goal_i = "Prepare a planting checklist"
    data_i.model.add_user_statement("goal", goal_i)
    ResearchKB(di, embedder=SemanticEmbedder("v1")).ingest(
        "Planning guide", "Test publication", "Write a checklist to plan the planting."
    )
    ctx_i = ContextAssembler(data_i.model, data_i.store, embedder=SemanticEmbedder("v2"))
    notes_i: list[str] = []

    class _IdxResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            notes_i.append(context["note"] or "")
            return "Okay."

    svc_i = TextTurnService(store=data_i.store, model=data_i.model, context=ctx_i, responder=_IdxResponder())
    asyncio.run(svc_i.turn("Planning a checklist", "en", session_id=sid_i))
    assert len(notes_i) == 1
    assert goal_i in notes_i[0]

    # 4. Concurrent OCR correction during stale reindex preserves corrected text in search.
    do = tmp_path / "r7_ocr_race"
    do.mkdir()
    kb_o = ResearchKB(do, embedder=SemanticEmbedder())
    old_txt = "Deep pressure can help with sensory overload."
    new_txt = "A checklist can help with planning."
    res_o = kb_o.ingest_bytes(old_txt.encode(), "guide.txt", "text/plain")
    doc_o = int(res_o["document_id"])
    doc_detail = kb_o.document(doc_o)
    assert doc_detail is not None
    anchor_o = str(cast(list[dict[str, object]], doc_detail["blocks"])[0]["anchor"])
    orig_embed_o = kb_o.embedder.embed_documents

    def embed_with_correction(texts: list[str]) -> object:
        vals = orig_embed_o(texts)
        monkeypatch.setattr(kb_o.embedder, "embed_documents", orig_embed_o)
        assert kb_o.correct_block(doc_o, anchor_o, new_txt)
        return vals

    monkeypatch.setattr(kb_o.embedder, "embed_documents", embed_with_correction)
    kb_o.reindex(doc_o)
    assert [hit["text"] for hit in kb_o.query("sensory overload")] == []
    assert [hit["text"] for hit in kb_o.query("planning checklist")] == [new_txt]

    # 5. Forced upload overlapping explicit delete writes fresh source bytes before publishing.
    df = tmp_path / "r7_force_delete"
    df.mkdir()
    kb_f = ResearchKB(df, embedder=SemanticEmbedder())
    src_f = b"Walking in the park is pleasant."
    first_f = int(kb_f.ingest_bytes(src_f, "guide.txt", "text/plain")["document_id"])
    orig_stage_f = research._research_stage  # pyright: ignore[reportPrivateUsage]
    stage_calls = 0

    @contextmanager
    def stage_with_delete(name: str) -> Generator[None]:
        nonlocal stage_calls
        if name == "db":
            stage_calls += 1
            if stage_calls == 2:
                assert kb_f.delete_document(first_f)
        with orig_stage_f(name):  # type: ignore[arg-type]
            yield

    monkeypatch.setattr(research, "_research_stage", stage_with_delete)
    done_f = kb_f.ingest_bytes(src_f, "guide.txt", "text/plain", force=True)
    assert done_f["status"] == "indexed"
    exported_docs = cast(list[dict[str, object]], kb_f.export_all()["documents"])
    assert len(exported_docs) == 1
    assert exported_docs[0]["artifact_base64"] == base64.b64encode(src_f).decode()


@pytest.mark.parametrize(
    ("claim", "topic", "lang", "reply", "answer", "heard"),
    [
        ("Se salta el almuerzo", "almuerzo", "es", "Noto que él se salta el almuerzo. ¿Es correcto?", "Sí", False),
        ("Se salta el almuerzo", "almuerzo", "es", "Noto que te saltas el almuerzo. ¿Es correcto?", "Sí", True),
        ("Skips lunch", "lunch", "es", "Hoy he notado que te saltas el almuerzo. ¿Es correcto?", "Sí", True),
        (
            "Enjoys painting and pottery",
            "pottery",
            "en",
            "You enjoy painting and pottery but your appointment is tomorrow. Is that right?",
            "Yes",
            False,
        ),
        (
            "Enjoys painting and pottery",
            "pottery",
            "en",
            "You enjoy painting and pottery. Is that right?",
            "Yes",
            True,
        ),
    ],
)
def test_r8_consent_spanish_accents_auxiliary_and_contrastive_clauses(
    tmp_path: Path,
    claim: str,
    topic: str,
    lang: str,
    reply: str,
    answer: str,
    heard: bool,
) -> None:
    """R8 P1 #2 & P2 #1: accented Spanish él, first-person auxiliary he, and contrastive clause switch."""
    test_r3_consent_polarity_paraphrase_and_intervening_turn_contracts(
        tmp_path, claim, topic, lang, reply, answer, heard
    )


def test_r8_research_delete_window_ocr_restart_distillation_revalidation_and_topics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8 P1 #1, #5, #6, #7 & P2 #2, #3, #4: forced upload delete window, interrupted OCR restart, distillation/revalidation revisions, assembler stale reflection/research, and topic precision."""
    import base64
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime, timedelta

    from therapy.knowledge import research

    # 1. Shared aspectual verbs never raise unrelated private topics; direct-object proper nouns do in EN/ES/PT.
    topic_cases = [
        ("en", "I am learning to manage panic attacks", "I am learning to cook", False),
        ("en", "I am learning to manage panic attacks", "Can we discuss my panic attacks?", True),
        ("en", "I play Minecraft", "Can we talk about Minecraft?", True),
        ("es", "Me encanta Minecraft", "Quiero hablar de Minecraft", True),
        ("pt", "Eu adoro Minecraft", "Quero falar de Minecraft", True),
    ]
    for idx, (lang, claim_stmt, query, expect) in enumerate(topic_cases):
        dt = tmp_path / f"r8_topic_{idx}"
        dt.mkdir()
        data_t = DataSovereignty(dt)
        sid_t = data_t.store.create_session()
        node_t = data_t.model.add_user_statement("pattern", claim_stmt)
        assert node_t is not None
        assert data_t.model.edit_node(node_t, never_initiate=True)
        ctx_t = ContextAssembler(data_t.model, data_t.store, embedder=SemanticTestEmbedder())
        note_t = ctx_t.assemble(query, sid_t)["note"] or ""
        assert (claim_stmt in note_t) == expect, (lang, query, note_t)

    # 2. Forced upload overlapping delete commit before unlink writes fresh uniquely owned source bytes.
    dr = tmp_path / "r8_force_delete_window"
    dr.mkdir()
    kb_r = ResearchKB(dr, embedder=SemanticEmbedder())
    src_r = b"Walking in the park is pleasant."
    first_r = kb_r.ingest_bytes(src_r, "guide.txt", "text/plain")
    first_doc = kb_r.document(int(first_r["document_id"]))
    assert first_doc is not None
    orig_path_r = dr / str(first_doc["artifact_path"])
    before_ins, after_del_commit, upload_done = threading.Event(), threading.Event(), threading.Event()
    orig_stage_r = research._research_stage  # pyright: ignore[reportPrivateUsage]
    db_stages = 0

    @contextmanager
    def stage_r(name: str) -> Generator[None]:
        nonlocal db_stages
        if threading.current_thread().name.startswith("r8-uploader") and name == "db":
            db_stages += 1
            if db_stages == 2:
                before_ins.set()
                assert after_del_commit.wait(10)
        if threading.current_thread().name.startswith("r8-deleter") and name == "artifact":
            assert orig_path_r.exists()
            after_del_commit.set()
            assert upload_done.wait(10)
        with orig_stage_r(name):  # type: ignore[arg-type]
            yield

    monkeypatch.setattr(research, "_research_stage", stage_r)
    with (
        ThreadPoolExecutor(1, thread_name_prefix="r8-uploader") as up_pool,
        ThreadPoolExecutor(1, thread_name_prefix="r8-deleter") as del_pool,
    ):
        up_fut = up_pool.submit(kb_r.ingest_bytes, src_r, "guide.txt", "text/plain", force=True)
        assert before_ins.wait(10)
        del_fut = del_pool.submit(kb_r.delete_document, int(first_r["document_id"]))
        try:
            res_r = up_fut.result(10)
            assert res_r["status"] == "indexed"
        finally:
            upload_done.set()
        assert del_fut.result(10)
    monkeypatch.setattr(research, "_research_stage", orig_stage_r)
    exported_r = cast(list[dict[str, object]], kb_r.export_all()["documents"])
    assert len(exported_r) == 1
    assert exported_r[0]["artifact_base64"] == base64.b64encode(src_r).decode()

    # 3. Interrupted OCR rebuild invalidates stale index and rebuilds cleanly on restart.
    do = tmp_path / "r8_ocr_restart"
    do.mkdir()
    kb_o = ResearchKB(do, embedder=SemanticEmbedder())
    old_o = "Deep pressure can help with sensory overload."
    new_o = "A checklist can help with planning."
    doc_o = int(kb_o.ingest_bytes(old_o.encode(), "guide.txt", "text/plain")["document_id"])
    doc_o_detail = kb_o.document(doc_o)
    assert doc_o_detail is not None
    anchor_o = str(cast(list[dict[str, object]], doc_o_detail["blocks"])[0]["anchor"])

    def fail_embed(_texts: list[str]) -> object:
        raise RuntimeError("embedding backend temporarily unavailable")

    with monkeypatch.context() as mp:
        mp.setattr(kb_o.embedder, "embed_documents", fail_embed)
        with pytest.raises(RuntimeError, match="temporarily unavailable"):
            kb_o.correct_block(doc_o, anchor_o, new_o)
    restarted_o = ResearchKB(do, embedder=SemanticEmbedder())
    assert [hit["text"] for hit in restarted_o.query("sensory overload")] == []
    assert [hit["text"] for hit in restarted_o.query("planning checklist")] == [new_o]

    # 4. Distillation making a claim private and revalidation sweep both invalidate in-flight HTTP notes.
    def _verify_inflight_invalidation(change_kind: str) -> None:
        ds = tmp_path / f"r8_snap_{change_kind}"
        ds.mkdir()
        store_s, model_s, sid_s, _c_s, _ins_s, ctx_s = _make_lunch_fixture(ds)
        stmt_s = "Plant the orange tulips"
        node_s = model_s.add_user_statement("thread", stmt_s)
        assert node_s is not None
        earlier_s = store_s.create_session()
        orig_style_s = store_s.get_conversation_style
        seen_s: list[str] = []

        def mutate_in_style() -> str:
            st = orig_style_s()
            if change_kind == "make-private":
                model_s.apply_distillation(
                    session_id=earlier_s,
                    extractor_version="r8-test-v1",
                    inbox_ids=[],
                    candidates=[
                        {
                            "kind": "node",
                            "type": "thread",
                            "statement": stmt_s,
                            "never_initiate": True,
                            "quotes": [{"text": stmt_s, "language": "en"}],
                        }
                    ],
                )
            else:
                assert model_s.revalidate_stale(datetime.now(UTC) + timedelta(days=60)) > 0
            return st

        class _SnapReply:
            async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
                del text
                seen_s.append(context["note"] or "")
                return "Okay."

        with monkeypatch.context() as mp:
            mp.setattr(store_s, "get_conversation_style", mutate_in_style)
            asyncio.run(
                TextTurnService(store=store_s, model=model_s, context=ctx_s, responder=_SnapReply()).turn(
                    "How are things today?", "en", session_id=sid_s
                )
            )
        assert len(seen_s) == 1
        assert stmt_s not in seen_s[0]

    for kind_name in ("make-private", "due-for-revalidation"):
        _verify_inflight_invalidation(kind_name)

    # 5. Mid-assembly claim edit drops stale reflection wording; mid-assembly OCR edit drops stale passage.
    da = tmp_path / "r8_asm_edit"
    da.mkdir()
    store_a, model_a, sid_a, claim_a, _ins_a, ctx_a = _make_lunch_fixture(da)
    with monkeypatch.context() as mp:
        def edit_claim(*_args: object, **_kwargs: object) -> str:
            assert model_a.edit_node(claim_a, statement="Prefers breakfast")
            return ""

        mp.setattr(ctx_a.research, "grounding_context", edit_claim)
        with deferred_insight_delivery(store_a.transcript_generation()):
            out_a = ctx_a.assemble("lunch", sid_a)
    assert "Skips lunch" not in (out_a["note"] or "")

    db = tmp_path / "r8_asm_research"
    db.mkdir()
    data_b = DataSovereignty(db)
    sid_b = data_b.store.create_session()
    emb_b = SemanticEmbedder()
    kb_b = ResearchKB(db, embedder=emb_b)
    doc_b = int(kb_b.ingest_bytes(old_o.encode(), "guide.txt", "text/plain")["document_id"])
    doc_b_detail = kb_b.document(doc_b)
    assert doc_b_detail is not None
    anchor_b = str(cast(list[dict[str, object]], doc_b_detail["blocks"])[0]["anchor"])
    ctx_b = ContextAssembler(data_b.model, data_b.store, embedder=emb_b)
    ctx_b.research = kb_b
    orig_ground_b = kb_b.grounding_context
    with monkeypatch.context() as mp:
        def correct_mid_ground(*args: object, **kwargs: object) -> str:
            before = orig_ground_b(*args, **kwargs)  # type: ignore[arg-type]
            assert kb_b.correct_block(doc_b, anchor_b, new_o)
            return before

        mp.setattr(kb_b, "grounding_context", correct_mid_ground)
        with deferred_insight_delivery(data_b.store.transcript_generation()):
            out_b = ctx_b.assemble("sensory overload", sid_b)
    assert old_o not in (out_b["note"] or "")


def test_r9_release_gate_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9 P1/P2 release-gate regressions across consent, private topics, HTTP handoff, research, and edges."""
    import threading
    import time as time_mod
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime, timedelta

    from therapy.dialogue import text_turn as text_turn_mod
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.user_model import meaningful_topic_overlap
    from therapy.memory.store import (
        AnswerMembershipConflict,
        StaleTranscriptGenerationError,
    )
    from therapy.observability import telemetry as telemetry_mod

    # 1. Consent: coordinated claims require all coordinated objects and reject extra propositions (EN/ES/PT);
    #    two-word "Learning French" claim confirms with or without preamble.
    def _delivered(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "1",
            "delivery_token": "tok-1",
            "claim_kind": "node",
            "claim_id": 1,
            "reflection": f"Notice: {claim}",
        }

    consent_cases = [
        ("Enjoys painting and pottery", "You enjoy painting. Is that right?", False),
        ("Enjoys painting and pottery", "You enjoy pottery. Is that right?", False),
        (
            "Enjoys painting and pottery",
            "You enjoy painting and pottery and your appointment is tomorrow. Is that right?",
            False,
        ),
        ("Enjoys painting and pottery", "You enjoy painting and pottery. Is that right?", True),
        ("Learning French", "You are learning French. Is that right?", True),
        ("Learning French", "I notice you are learning French. Is that right?", True),
        ("Disfruta la pintura y la ceramica", "Disfrutas la pintura. Es cierto?", False),
        (
            "Disfruta la pintura y la ceramica",
            "Disfrutas la pintura y la ceramica y tu cita es manana. Es cierto?",
            False,
        ),
        (
            "Disfruta la pintura y la ceramica",
            "Disfrutas la pintura y la ceramica. Es cierto?",
            True,
        ),
        (
            "Gosta de pintura e ceramica",
            "Voce gosta de pintura e ceramica e o compromisso e amanha. Esta certo?",
            False,
        ),
        ("Gosta de pintura e ceramica", "Voce gosta de pintura e ceramica. Esta certo?", True),
    ]
    for claim, reply, expected in consent_cases:
        assert reflection_surfaced_in_reply(reply, _delivered(claim)) is expected, (
            claim,
            reply,
        )

    # 2. Private topics: incidental shared person or shared activity verb never surfaces private memory.
    topic_cases = [
        ("My friend Alex drives me to piano rehearsals", "What birthday gift should I get Alex?", False),
        ("My friend Alex drives me to piano rehearsals", "Can we discuss my piano rehearsals?", True),
        ("I play Minecraft", "I play tennis", False),
        ("I play Minecraft", "Can we talk about Minecraft?", True),
        ("I play Minecraft", "Hablemos de Minecraft", True),
    ]
    for claim, query, expected in topic_cases:
        assert meaningful_topic_overlap(query, claim) is expected, (claim, query)

    # 3. OCR correction respects never_store inside the transaction.
    d_ocr = tmp_path / "r9_ocr"
    d_ocr.mkdir()
    data_ocr = DataSovereignty(d_ocr)
    kb_ocr = ResearchKB(d_ocr, embedder=SemanticEmbedder())
    orig_text = "A checklist can help with planning."
    doc_ocr = int(kb_ocr.ingest_bytes(orig_text.encode(), "guide.txt", "text/plain")["document_id"])
    doc_detail = kb_ocr.document(doc_ocr)
    assert doc_detail is not None
    anchor_ocr = str(cast(list[dict[str, object]], doc_detail["blocks"])[0]["anchor"])
    data_ocr.model.add_boundary("never_store", "cobalt")
    with pytest.raises(ValueError, match="never_store"):
        kb_ocr.correct_block(doc_ocr, anchor_ocr, "A cobalt checklist helps with planning.")
    after_detail = kb_ocr.document(doc_ocr)
    assert after_detail is not None
    assert str(cast(list[dict[str, object]], after_detail["blocks"])[0]["text"]) == orig_text

    # 4. Forced reimport drops removed grounding even when block count and max edited_at stay identical.
    d_reimp = tmp_path / "r9_reimport"
    d_reimp.mkdir()
    data_reimp = DataSovereignty(d_reimp)
    sid_reimp = data_reimp.store.create_session()
    emb_reimp = SemanticEmbedder()
    kb_reimp = ResearchKB(d_reimp, embedder=emb_reimp)
    restored_text = "A checklist can help with planning."
    corrected_text = "Deep pressure can help with sensory overload."
    doc1 = int(kb_reimp.ingest_bytes(restored_text.encode(), "guide.txt", "text/plain")["document_id"])
    d1_detail = kb_reimp.document(doc1)
    assert d1_detail is not None
    a1 = str(cast(list[dict[str, object]], d1_detail["blocks"])[0]["anchor"])
    assert kb_reimp.correct_block(doc1, a1, corrected_text)
    doc2 = int(kb_reimp.ingest_bytes(b"An unrelated guide.", "other.txt", "text/plain")["document_id"])
    d2_detail = kb_reimp.document(doc2)
    assert d2_detail is not None
    a2 = str(cast(list[dict[str, object]], d2_detail["blocks"])[0]["anchor"])
    assert kb_reimp.correct_block(doc2, a2, "Another unrelated passage.")
    ctx_reimp = ContextAssembler(data_reimp.model, data_reimp.store, embedder=emb_reimp)
    ctx_reimp.research = kb_reimp
    orig_ground_r = kb_reimp.grounding_context
    with monkeypatch.context() as mp:
        def reimport_mid(*args: object, **kwargs: object) -> str:
            before = orig_ground_r(*args, **kwargs)  # type: ignore[arg-type]
            assert corrected_text in before
            kb_reimp.ingest_bytes(restored_text.encode(), "guide.txt", "text/plain", force=True)
            return before

        mp.setattr(kb_reimp, "grounding_context", reimport_mid)
        with deferred_insight_delivery(data_reimp.store.transcript_generation()):
            out_reimp = ctx_reimp.assemble("sensory overload", sid_reimp)
    assert corrected_text not in (out_reimp["note"] or "")

    # 5. Mid-recall revalidation sweep excludes due edges.
    d_edge = tmp_path / "r9_edge"
    d_edge.mkdir()
    data_edge = DataSovereignty(d_edge)
    sid_edge = data_edge.store.create_session()
    na = data_edge.model.add_user_statement("identity_fact", "Lives in Lisbon.")
    nb = data_edge.model.add_user_statement("preference", "Prefers quiet mornings.")
    assert na is not None
    assert nb is not None
    edge_stmt = "Quiet Lisbon mornings restore energy."
    eid = data_edge.model.add_user_edge(na, nb, "supports", statement=edge_stmt)
    assert eid is not None
    ctx_edge = ContextAssembler(data_edge.model, data_edge.store, embedder=SemanticEmbedder())
    with monkeypatch.context() as mp:
        def sweep_edge(*_args: object, **_kwargs: object) -> str:
            assert data_edge.model.revalidate_stale(datetime.now(UTC) + timedelta(days=60)) >= 1
            return ""

        mp.setattr(ctx_edge.research, "grounding_context", sweep_edge)
        with deferred_insight_delivery(data_edge.store.transcript_generation()):
            out_edge = ctx_edge.assemble("quiet mornings in Lisbon", sid_edge)
    assert edge_stmt not in (out_edge["note"] or "")

    # 6. HTTP handoff rejects same-owner restore after final worker read, direct-store session delete,
    #    and honours FOREGROUND_REPLY_DEADLINE_S on a queued initial revision read.
    d_rest = tmp_path / "r9_restore"
    d_rest.mkdir()
    data_rest = DataSovereignty(d_rest)
    sid_rest = data_rest.store.create_session()
    snap_rest = data_rest.export_snapshot()
    calls_rest: list[str] = []

    class _RecordingResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del context
            calls_rest.append(text)
            return "Okay."

    ctx_rest = ContextAssembler(data_rest.model, data_rest.store, embedder=SemanticEmbedder())
    svc_rest = TextTurnService(
        store=data_rest.store, model=data_rest.model, context=ctx_rest, responder=_RecordingResponder()
    )
    orig_rit = text_turn_mod.run_in_thread
    read_count = 0

    async def restore_behind_worker(lane: object, fn: object, *args: object, **kw: object) -> object:
        nonlocal read_count
        if getattr(fn, "__name__", "") == "_read_memory_revision":
            read_count += 1
            result = cast(object, await orig_rit(lane, fn, *args, **kw))  # type: ignore[arg-type]
            if read_count == 2:
                data_rest.restore_snapshot(snap_rest)
            return result
        return cast(object, await orig_rit(lane, fn, *args, **kw))  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(text_turn_mod, "run_in_thread", restore_behind_worker)
        with pytest.raises(StaleTranscriptGenerationError):
            asyncio.run(svc_rest.turn("Continue please.", "en", session_id=sid_rest))
    assert calls_rest == []

    # Direct-store deletion before dispatch rejects handoff.
    d_del = tmp_path / "r9_del"
    d_del.mkdir()
    data_del = DataSovereignty(d_del)
    sid_del = data_del.store.create_session()
    ctx_del = ContextAssembler(data_del.model, data_del.store, embedder=SemanticEmbedder())
    svc_del = TextTurnService(
        store=data_del.store, model=data_del.model, context=ctx_del, responder=_RecordingResponder()
    )
    orig_style_del = data_del.store.get_conversation_style

    def delete_before_dispatch() -> str:
        data_del.model.delete_session_evidence(sid_del, remove_derived=True)
        assert data_del.store.delete_session(sid_del, mode="remove_derived")
        return orig_style_del()

    with monkeypatch.context() as mp:
        mp.setattr(data_del.store, "get_conversation_style", delete_before_dispatch)
        with pytest.raises(AnswerMembershipConflict):
            asyncio.run(svc_del.turn("Continue please.", "en", session_id=sid_del))
    assert calls_rest == []

    # Queued initial revision read respects FOREGROUND_REPLY_DEADLINE_S.
    d_dl = tmp_path / "r9_deadline"
    d_dl.mkdir()
    data_dl = DataSovereignty(d_dl)
    sid_dl = data_dl.store.create_session()
    ctx_dl = ContextAssembler(data_dl.model, data_dl.store, embedder=SemanticEmbedder())
    svc_dl = TextTurnService(
        store=data_dl.store, model=data_dl.model, context=ctx_dl, responder=_RecordingResponder()
    )
    gate = threading.Event()
    pool = ThreadPoolExecutor(1)
    default_exec = telemetry_mod.executor_for
    first_seen = False

    async def queued_first(lane: object, fn: object, *args: object, **kw: object) -> object:
        nonlocal first_seen
        if getattr(fn, "__name__", "") == "_read_memory_revision" and not first_seen:
            first_seen = True
            pool.submit(gate.wait, 3)
            asyncio.get_running_loop().call_later(0.85, gate.set)
        return cast(object, await orig_rit(lane, fn, *args, **kw))  # type: ignore[arg-type]

    def _patched_executor(lane: telemetry_mod.WorkloadClass) -> ThreadPoolExecutor:
        return pool if lane == telemetry_mod.WorkloadClass.REALTIME else default_exec(lane)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(text_turn_mod, "FOREGROUND_REPLY_DEADLINE_S", 0.25)
            mp.setattr(telemetry_mod, "executor_for", _patched_executor)
            mp.setattr(text_turn_mod, "run_in_thread", queued_first)
            t0 = time_mod.monotonic()
            with pytest.raises(TimeoutError):
                asyncio.run(svc_dl.turn("Hello", "en", session_id=sid_dl))
            elapsed = time_mod.monotonic() - t0
        assert first_seen
        assert calls_rest == []
        assert elapsed < 0.65, elapsed
    finally:
        gate.set()
        pool.shutdown()


def test_r10_release_gate_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R10 P1/P2 regressions: atomic turn admission, preserved-source boundary purge, and EN/ES/PT consent/topic precision."""
    import base64
    from datetime import UTC, datetime, timedelta

    from therapy.dialogue import text_turn as text_turn_mod
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.user_model import meaningful_topic_overlap
    from therapy.memory.store import (
        AnswerMembershipConflict,
        StaleTranscriptGenerationError,
    )

    # 1. R10 P1 #4, #5, P2 #8: negative contractions, substituted objects, shared-object trailing predicates, repeated subject.
    def _delivered(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "1",
            "delivery_token": "tok-r10",
            "claim_kind": "node",
            "claim_id": 1,
            "reflection": f"Notice: {claim}",
        }

    consent_cases = [
        ("Learning French", "You aren't learning French. Is that right?", False),
        (
            "Learning French and studying Japanese",
            "You are learning French and studying Japanese. Is that right?",
            True,
        ),
        (
            "Learning French and studying Japanese",
            "You are learning French and studying Italian. Is that right?",
            False,
        ),
        (
            "Enjoys painting and pottery",
            "You enjoy painting and pottery and sell pottery. Is that right?",
            False,
        ),
        (
            "Enjoys painting and teaches pottery",
            "You enjoy painting and you teach pottery. Is that right?",
            True,
        ),
        (
            "Estudias francés y practicas japonés",
            "Estudias francés y practicas japonés. ¿Es correcto?",
            True,
        ),
        (
            "Estudias francés y practicas japonés",
            "Estudias francés y practicas italiano. ¿Es correcto?",
            False,
        ),
        (
            "Disfrutas la pintura y la cerámica",
            "Disfrutas la pintura y la cerámica y vendes cerámica. ¿Es correcto?",
            False,
        ),
        (
            "Estuda francês e pratica japonês",
            "Você estuda francês e pratica japonês. Entendi direito?",
            True,
        ),
        (
            "Estuda francês e pratica japonês",
            "Você estuda francês e pratica italiano. Entendi direito?",
            False,
        ),
        (
            "Gosta de pintura e cerâmica",
            "Você gosta de pintura e cerâmica e vende cerâmica. Entendi direito?",
            False,
        ),
    ]
    for claim, reply, expected in consent_cases:
        assert reflection_surfaced_in_reply(reply, _delivered(claim)) is expected, (
            claim,
            reply,
        )

    # 2. R10 P1 #6, P2 #7: sentence-initial person names, ES/PT light verbs, and Minecraft with purpose modifiers.
    topic_cases = [
        ("Alex drives me to piano rehearsals", "What birthday gift should I get Alex?", False),
        ("Alex me lleva al ensayo de piano", "¿Qué regalo le compro a Alex?", False),
        ("Alex me leva aos ensaios de piano", "Qual presente devo comprar para Alex?", False),
        ("I play Minecraft to relax", "Can we talk about Minecraft?", True),
        ("Juego a Minecraft para relajarme", "Quiero hablar de Minecraft", True),
        ("Eu jogo Minecraft para relaxar", "Quero falar de Minecraft", True),
        ("Tomo clases de ballet", "Tomo café después de comer", False),
        ("Tomo aulas de balé", "Tomo café depois do almoço", False),
    ]
    for claim, query, expected in topic_cases:
        assert meaningful_topic_overlap(query, claim) is expected, (claim, query)

    # 3. R10 P1 #3: never_store matches preserved original source bytes after an OCR edit removes the term.
    d_src = tmp_path / "r10_source"
    d_src.mkdir()
    data_src = DataSovereignty(d_src)
    kb_src = ResearchKB(d_src, embedder=SemanticEmbedder())
    raw_src = b"A cobalt guide for the garden."
    doc_src = int(kb_src.ingest_bytes(raw_src, "guide.txt", "text/plain")["document_id"])
    detail_src = kb_src.document(doc_src)
    assert detail_src is not None
    anchor_src = str(cast(list[dict[str, object]], detail_src["blocks"])[0]["anchor"])
    assert kb_src.correct_block(doc_src, anchor_src, "A planting guide for the garden.")
    preview_src = data_src.model.preview_boundary("never_store", "cobalt")
    assert preview_src["research_documents"] == 1
    removed_src = data_src.model.add_boundary(
        "never_store", "cobalt", expected_total=preview_src["total"]
    )
    assert removed_src["research_documents_removed"] == 1
    export_files = cast(list[dict[str, object]], data_src.export_snapshot()["files"])
    exported_bytes = [
        base64.b64decode(str(f["content_base64"]))
        for f in export_files
        if str(f["path"]).startswith("research/")
    ]
    assert raw_src not in exported_bytes
    assert kb_src.export_all()["documents"] == []

    # 4. R10 P1 #1 & #2: atomic verify_turn_admission catches restore/delete after membership checks
    #    and drops stale memory note when edit/revalidation commits after the final worker sample.
    d_adm = tmp_path / "r10_admission"
    d_adm.mkdir()
    data_adm = DataSovereignty(d_adm)
    sid_adm = data_adm.store.create_session()
    snap_adm = data_adm.export_snapshot()
    calls_adm: list[str] = []

    class _NoteCapture:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            calls_adm.append(context["note"] or "")
            return "Okay."

    ctx_adm = ContextAssembler(data_adm.model, data_adm.store, embedder=SemanticEmbedder())
    svc_adm = TextTurnService(
        store=data_adm.store, model=data_adm.model, context=ctx_adm, responder=_NoteCapture()
    )
    orig_del_check = data_adm.store.session_deleted
    restored_once = False

    def restore_during_membership(session_id: str) -> bool:
        nonlocal restored_once
        val = orig_del_check(session_id)
        if not restored_once:
            restored_once = True
            data_adm.restore_snapshot(snap_adm)
        return val

    with monkeypatch.context() as mp:
        mp.setattr(data_adm.store, "session_deleted", restore_during_membership)
        with pytest.raises(StaleTranscriptGenerationError):
            asyncio.run(svc_adm.turn("Hello", "en", session_id=sid_adm))
    assert calls_adm == []

    d_del2 = tmp_path / "r10_delete_final"
    d_del2.mkdir()
    data_del2 = DataSovereignty(d_del2)
    sid_del2 = data_del2.store.create_session()
    ctx_del2 = ContextAssembler(data_del2.model, data_del2.store, embedder=SemanticEmbedder())
    svc_del2 = TextTurnService(
        store=data_del2.store, model=data_del2.model, context=ctx_del2, responder=_NoteCapture()
    )
    orig_has = data_del2.store.has_session
    deleted_once = False

    def delete_during_has_session(session_id: str) -> bool:
        nonlocal deleted_once
        exists = orig_has(session_id)
        if exists and not deleted_once:
            deleted_once = True
            assert data_del2.store.delete_session(session_id, mode="remove_derived")
        return exists

    with monkeypatch.context() as mp:
        mp.setattr(data_del2.store, "has_session", delete_during_has_session)
        with pytest.raises(AnswerMembershipConflict):
            asyncio.run(svc_del2.turn("Hello", "en", session_id=sid_del2))
    assert calls_adm == []

    d_rev = tmp_path / "r10_rev_after_worker"
    d_rev.mkdir()
    data_rev = DataSovereignty(d_rev)
    sid_rev = data_rev.store.create_session()
    old_stmt = "Make a green garden bench"
    node_rev = data_rev.model.add_user_statement("thread", old_stmt)
    assert node_rev is not None
    ctx_rev = ContextAssembler(data_rev.model, data_rev.store, embedder=SemanticEmbedder())
    svc_rev = TextTurnService(
        store=data_rev.store, model=data_rev.model, context=ctx_rev, responder=_NoteCapture()
    )
    orig_rit = text_turn_mod.run_in_thread
    rev_reads = 0

    async def revalidate_behind_worker(lane: object, fn: object, *args: object, **kw: object) -> object:
        nonlocal rev_reads
        result = cast(object, await orig_rit(lane, fn, *args, **kw))  # type: ignore[arg-type]
        if getattr(fn, "__name__", "") == "_read_memory_revision":
            rev_reads += 1
            if rev_reads == 2:
                assert data_rev.model.revalidate_stale(datetime.now(UTC) + timedelta(days=90)) >= 1
        return result

    with monkeypatch.context() as mp:
        mp.setattr(text_turn_mod, "run_in_thread", revalidate_behind_worker)
        asyncio.run(svc_rev.turn("Let's plan the garden bench.", "en", session_id=sid_rev))
    assert len(calls_adm) == 1
    assert old_stmt not in calls_adm[0]


def test_r11_release_gate_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11 P1/P2 regressions: format-aware source matching (no PDF /Kids false purge, HTML/PNG purge, restore filter), off-loop write-locked admission, policy conflict propagation, and EN/ES/PT clause alignment."""
    import base64
    import threading

    import pymupdf

    from therapy import database as db_mod
    from therapy import extensions as ext_mod
    from therapy.extensions import ReplyPolicyOverride, WorkerPolicy
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.user_model import meaningful_topic_overlap
    from therapy.memory.store import AnswerMembershipConflict

    # 1. R11 P1 #1 & #4: PDF /Kids schema never triggers never_store 'kids', while HTML entities & corrected TXT/PDF purge cleanly.
    d_fmt = tmp_path / "r11_formats"
    d_fmt.mkdir()
    data_fmt = DataSovereignty(d_fmt)
    kb_fmt = ResearchKB(d_fmt, embedder=SemanticEmbedder())
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=780, height=180)
        page.insert_text((35, 65), "The garden needs more sunlight.", fontsize=16)  # pyright: ignore[reportUnknownMemberType]
        garden_pdf = bytes(pdf.tobytes(deflate=True))  # pyright: ignore[reportUnknownMemberType]
    assert b"/Kids" in garden_pdf
    kb_fmt.ingest_bytes(garden_pdf, "garden.pdf", "application/pdf")
    prev_kids = data_fmt.model.preview_boundary("never_store", "kids")
    assert prev_kids["research_documents"] == 0
    rem_kids = data_fmt.model.add_boundary("never_store", "kids", expected_total=prev_kids["total"])
    assert rem_kids["research_documents_removed"] == 0
    assert len(cast(list[object], kb_fmt.export_all()["documents"])) == 1

    # HTML entity & corrected TXT restore round-trip preserve never_store 'cobalt'.
    d_html = tmp_path / "r11_html"
    d_html.mkdir()
    data_html = DataSovereignty(d_html)
    kb_html = ResearchKB(d_html, embedder=SemanticEmbedder())
    html_raw = b"<html><body><p>A co&#98;alt guide for the garden.</p></body></html>"
    h_doc = int(kb_html.ingest_bytes(html_raw, "guide.html", "text/html")["document_id"])
    h_detail = kb_html.document(h_doc)
    assert h_detail is not None
    h_anchor = str(cast(list[dict[str, object]], h_detail["blocks"])[0]["anchor"])
    assert kb_html.correct_block(h_doc, h_anchor, "A guide for the garden.")
    h_backup = data_html.export_snapshot()
    h_prev = data_html.model.preview_boundary("never_store", "cobalt")
    assert h_prev["research_documents"] == 1
    assert data_html.model.add_boundary("never_store", "cobalt", expected_total=h_prev["total"])["research_documents_removed"] == 1
    assert kb_html.export_all()["documents"] == []
    # R11 P1 #3: restoring earlier backup with corrected block keeps original bytes excluded under active rule.
    data_html.restore_snapshot(h_backup)
    snap_after = data_html.export_snapshot()
    files_after = cast(list[dict[str, object]], snap_after["files"])
    assert html_raw not in [base64.b64decode(str(f["content_base64"])) for f in files_after]
    assert kb_html.export_all()["documents"] == []

    # 2. R11 P1 #5, #6, P2 #10: EN/ES/PT swapped objects, extra assertions using existing words, possessive role subjects, studies/study inflection.
    def _ins(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "1",
            "delivery_token": "tok-r11",
            "claim_kind": "node",
            "claim_id": 1,
            "reflection": f"Notice: {claim}",
        }

    r11_consent = [
        ("Teaches piano and studies pottery", "You teach pottery and study piano. Is that right?", False),
        ("Enseñas piano y estudias cerámica", "Enseñas cerámica y estudias piano. ¿Es correcto?", False),
        ("Ensina piano e estuda cerâmica", "Você ensina cerâmica e estuda piano. Entendi direito?", False),
        ("Teaches piano and studies pottery", "You teach piano and study pottery and teach pottery. Is that right?", False),
        ("Teaches piano and studies pottery", "You teach piano and you study pottery. Is that right?", True),
        ("Enseñas piano y estudias cerámica", "Tú enseñas piano y tú estudias cerámica. ¿Es correcto?", True),
        ("Ensina piano e estuda cerâmica", "Você ensina piano e você estuda cerâmica. Entendi direito?", True),
        ("Learning French", "Your teacher is learning French. Is that right?", False),
        ("Aprendiendo francés", "Tu profesor está aprendiendo francés. ¿Es correcto?", False),
        ("Aprendendo francês", "Seu professor está aprendendo francês. Entendi direito?", False),
    ]
    for claim, reply, expected in r11_consent:
        assert reflection_surfaced_in_reply(reply, _ins(claim)) is expected, (claim, reply)

    # 3. R11 P1 #7: general initial person, possessive role+name, comitative companion, explicit Minecraft with time modifier.
    r11_topics = [
        ("Alex organizes piano rehearsals", "What gift should I buy Alex?", False),
        ("Alex organiza ensayos de piano", "¿Qué regalo le compro a Alex?", False),
        ("Alex organiza ensaios de piano", "Qual presente devo comprar para Alex?", False),
        ("My coach Alex organizes piano rehearsals", "What gift should I buy Alex?", False),
        ("Mi entrenadora Alex organiza ensayos de piano", "¿Qué regalo le compro a Alex?", False),
        ("Meu treinador Alex organiza ensaios de piano", "Qual presente devo comprar para Alex?", False),
        ("I play piano with my aunt", "What gift should I buy my aunt?", False),
        ("Toco el piano con mi tía", "¿Qué regalo le compro a mi tía?", False),
        ("Toco piano com minha tia", "Qual presente devo comprar para minha tia?", False),
        ("I play Minecraft on Tuesdays", "Can we discuss Minecraft?", True),
        ("Juego a Minecraft los martes", "Quiero hablar de Minecraft", True),
        ("Eu jogo Minecraft nas terças", "Quero falar de Minecraft", True),
    ]
    for claim, query, expected in r11_topics:
        assert meaningful_topic_overlap(query, claim) is expected, (claim, query)

    # 4. R11 P2 #8 & #9: policy-guarded direct deletion propagates AnswerMembershipConflict (not fallback/500),
    #    and ALL database.owner_memory_revision reads run off the event loop.
    d_pol = tmp_path / "r11_policy_del"
    d_pol.mkdir()
    data_pol = DataSovereignty(d_pol)
    sid_pol = data_pol.store.create_session()
    ctx_pol = ContextAssembler(data_pol.model, data_pol.store, embedder=SemanticEmbedder())
    pol_calls: list[str] = []

    class _PolResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del context
            pol_calls.append(text)
            return "Okay."

    svc_pol = TextTurnService(
        store=data_pol.store, model=data_pol.model, context=ctx_pol, responder=_PolResponder()
    )
    orig_has_pol = data_pol.store.has_session
    del_pol_once = False

    def _delete_during_policy_has(session_id: str) -> bool:
        nonlocal del_pol_once
        exists = orig_has_pol(session_id)
        if exists and not del_pol_once:
            del_pol_once = True
            assert data_pol.store.delete_session(session_id, mode="remove_derived")
        return exists

    with monkeypatch.context() as mp:
        mp.setattr(
            ext_mod,
            "worker_policies",
            lambda: (
                WorkerPolicy(
                    reply_policy=lambda _ctx: ReplyPolicyOverride(
                        requires_draft_qualification=False,
                    )
                ),
            ),
        )
        mp.setattr(data_pol.store, "has_session", _delete_during_policy_has)
        with pytest.raises(AnswerMembershipConflict):
            asyncio.run(svc_pol.turn("Continue.", "en", session_id=sid_pol))
    assert pol_calls == []

    # Off-loop check across all database.owner_memory_revision calls.
    d_cost = tmp_path / "r11_offloop"
    d_cost.mkdir()
    data_cost = DataSovereignty(d_cost)
    sid_cost = data_cost.store.create_session()
    ctx_cost = ContextAssembler(data_cost.model, data_cost.store, embedder=SemanticEmbedder())
    svc_cost = TextTurnService(
        store=data_cost.store, model=data_cost.model, context=ctx_cost, responder=_PolResponder()
    )
    loop_ident = threading.get_ident()
    on_loop_flags: list[bool] = []
    orig_db_rev = db_mod.owner_memory_revision

    def _measure_rev(conn: sqlite3.Connection) -> tuple[str, int, int]:
        on_loop_flags.append(threading.get_ident() == loop_ident)
        return orig_db_rev(conn)

    with monkeypatch.context() as mp:
        mp.setattr(db_mod, "owner_memory_revision", _measure_rev)
        asyncio.run(svc_cost.turn("Hello", "en", session_id=sid_cost))
    assert len(on_loop_flags) >= 2
    assert not any(on_loop_flags), on_loop_flags


def test_r12_release_gate_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12 P1/P2 regressions: no generated-anchor false purge, visible HTML & mixed PDF OCR, offline-OCR restore safety, responder handoff & contention, and EN/ES/PT consent/topic precision."""
    import base64
    from io import BytesIO

    import pymupdf
    from PIL import Image, ImageDraw, ImageFont

    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.user_model import meaningful_topic_overlap
    from therapy.memory.store import AnswerMembershipConflict

    # 1. R12 P1 #1 & #4: generated <!-- anchor:... --> never triggers never_store 'anchor',
    #    while visible HTML <div> and inline <b> text DO purge cleanly.
    d_html = tmp_path / "r12_html"
    d_html.mkdir()
    data_html = DataSovereignty(d_html)
    kb_html = ResearchKB(d_html, embedder=SemanticEmbedder())
    clean_html = b"<html><body><p>The garden needs more sunlight.</p></body></html>"
    kb_html.ingest_bytes(clean_html, "garden.html", "text/html")
    prev_anchor = data_html.model.preview_boundary("never_store", "anchor")
    assert prev_anchor["research_documents"] == 0
    rem_anchor = data_html.model.add_boundary(
        "never_store", "anchor", expected_total=prev_anchor["total"]
    )
    assert rem_anchor["research_documents_removed"] == 0
    assert len(cast(list[object], kb_html.export_all()["documents"])) == 1

    for idx, markup in enumerate(
        (
            "<div>cobalt</div><p>The garden needs more sunlight.</p>",
            "<p>The co<b>ba</b>lt garden.</p>",
        )
    ):
        d_sub = tmp_path / f"r12_html_{idx}"
        d_sub.mkdir()
        ds = DataSovereignty(d_sub)
        kb = ResearchKB(d_sub, embedder=SemanticEmbedder())
        raw_h = f"<html><body>{markup}</body></html>".encode()
        kb.ingest_bytes(raw_h, "guide.html", "text/html")
        pr = ds.model.preview_boundary("never_store", "cobalt")
        assert pr["research_documents"] == 1
        rm = ds.model.add_boundary("never_store", "cobalt", expected_total=pr["total"])
        assert rm["research_documents_removed"] == 1
        assert kb.export_all()["documents"] == []

    # 2. R12 P1 #5: mixed PDF with >=40-char digital caption AND embedded scanned image of 'cobalt' purges cleanly.
    d_mix = tmp_path / "r12_mixedpdf"
    d_mix.mkdir()
    data_mix = DataSovereignty(d_mix)
    kb_mix = ResearchKB(d_mix, embedder=SemanticEmbedder())
    img = Image.new("RGB", (1300, 180), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 54)
    draw.text((50, 40), "A cobalt guide for the garden.", font=font, fill="black")
    buf = BytesIO()
    img.save(buf, format="PNG")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=860, height=400)
        page.insert_image(pymupdf.Rect(25, 50, 835, 164), stream=buf.getvalue())  # pyright: ignore[reportUnknownMemberType]
        page.insert_text(  # pyright: ignore[reportUnknownMemberType]
            (30, 205),
            "This caption describes the garden picture printed on this page.",
            fontsize=14,
        )
        mixed_pdf = bytes(pdf.tobytes(deflate=True))  # pyright: ignore[reportUnknownMemberType]
    kb_mix.ingest_bytes(mixed_pdf, "mixed.pdf", "application/pdf")
    prev_mix = data_mix.model.preview_boundary("never_store", "cobalt")
    assert prev_mix["research_documents"] == 1
    rem_mix = data_mix.model.add_boundary("never_store", "cobalt", expected_total=prev_mix["total"])
    assert rem_mix["research_documents_removed"] == 1
    assert kb_mix.export_all()["documents"] == []

    # 3. R12 P1 #3: restore under unavailable Tesseract keeps corrected PNG purged using cached original text.
    d_ocr = tmp_path / "r12_ocr_restore"
    d_ocr.mkdir()
    data_ocr = DataSovereignty(d_ocr)
    kb_ocr = ResearchKB(d_ocr, embedder=SemanticEmbedder())
    png_bytes = buf.getvalue()
    p_doc = int(kb_ocr.ingest_bytes(png_bytes, "scan.png", "image/png")["document_id"])
    p_detail = kb_ocr.document(p_doc)
    assert p_detail is not None
    for blk in cast(list[dict[str, object]], p_detail["blocks"]):
        if "cobalt" in str(blk["text"]).casefold():
            assert kb_ocr.correct_block(p_doc, str(blk["anchor"]), "A guide for the garden.")
    p_backup = data_ocr.export_snapshot()
    assert data_ocr.model.add_boundary("never_store", "cobalt")["research_documents_removed"] == 1
    empty_tess = tmp_path / "empty_tessdata"
    empty_tess.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("TESSDATA_PREFIX", str(empty_tess))
        data_ocr.restore_snapshot(p_backup)
    snap_ocr = data_ocr.export_snapshot()
    files_ocr = cast(list[dict[str, object]], snap_ocr["files"])
    assert png_bytes not in [base64.b64decode(str(f["content_base64"])) for f in files_ocr]
    assert kb_ocr.export_all()["documents"] == []

    # 4. R12 P1 #2: writer committing after verify_turn_admission returns is caught by confirm_responder_handoff.
    d_ho = tmp_path / "r12_handoff"
    d_ho.mkdir()
    data_ho = DataSovereignty(d_ho)
    sid_ho = data_ho.store.create_session()
    ho_calls: list[str] = []

    class _HoResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text
            ho_calls.append(context["note"] or "")
            return "Okay."

    ctx_ho = ContextAssembler(data_ho.model, data_ho.store, embedder=SemanticEmbedder())
    svc_ho = TextTurnService(
        store=data_ho.store, model=data_ho.model, context=ctx_ho, responder=_HoResponder()
    )
    orig_verify = data_ho.store.verify_turn_admission

    def delete_after_verify(session_id: str, expected_generation: str) -> tuple[str, int, int]:
        res = orig_verify(session_id, expected_generation)
        assert data_ho.store.delete_session(session_id, mode="remove_derived")
        return res

    with monkeypatch.context() as mp:
        mp.setattr(data_ho.store, "verify_turn_admission", delete_after_verify)
        with pytest.raises(AnswerMembershipConflict):
            asyncio.run(svc_ho.turn("Continue.", "en", session_id=sid_ho))
    assert ho_calls == []

    # 5. R12 P1 #6, #7, #8 & P2 #10: EN/ES/PT preference-activity swap, adverb/article possessive subjects,
    #    query-initial/lowercase Alex, modified companions, and statement-initial Minecraft.
    def _ins(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "1",
            "delivery_token": "tok-r12",
            "claim_kind": "node",
            "claim_id": 1,
            "reflection": f"Notice: {claim}",
        }

    r12_consent = [
        ("Enjoys painting and teaches pottery", "You enjoy pottery and you teach painting. Is that right?", False),
        ("Disfrutas la pintura y enseñas cerámica", "Disfrutas la cerámica y enseñas pintura. ¿Es correcto?", False),
        ("Te gusta la pintura y enseñas cerámica", "Te gusta la cerámica y enseñas pintura. ¿Es correcto?", False),
        ("Gosta de pintura e ensina cerâmica", "Você gosta de cerâmica e ensina pintura. Entendi direito?", False),
        ("Learning French", "Apparently your teacher is learning French. Is that right?", False),
        ("Aprendiendo francés", "Últimamente tu profesor está aprendiendo francés. ¿Es correcto?", False),
        ("Aprendendo francês", "O seu professor está aprendendo francês. Entendi direito?", False),
        ("Aprendiendo francés", "Tú dices que tu profesor está aprendiendo francés. ¿Es correcto?", False),
        ("Aprendiendo francés", "Tú estás aprendiendo francés. ¿Es correcto?", True),
        ("Enjoys painting and teaches pottery", "You enjoy painting and you teach pottery. Is that right?", True),
    ]
    for claim, reply, expected in r12_consent:
        assert reflection_surfaced_in_reply(reply, _ins(claim)) is expected, (claim, reply)

    r12_topics = [
        ("Alex organizes piano rehearsals", "Alex needs a birthday gift. Any ideas?", False),
        ("Alex organiza ensayos de piano", "Alex necesita un regalo. ¿Alguna idea?", False),
        ("Alex organiza ensaios de piano", "Alex precisa de um presente. Alguma ideia?", False),
        ("Alex organizes piano rehearsals", "what gift should i buy alex?", False),
        ("Minecraft calms me after rehearsals", "Can we talk about Minecraft?", True),
        ("Minecraft calma mis nervios", "¿Podemos hablar de Minecraft?", True),
        ("Minecraft acalma meus nervos", "Podemos falar de Minecraft?", True),
        ("I practice piano with my older aunt", "What gift should I buy my aunt?", False),
        ("Practico piano con mi querida tía", "¿Qué regalo le compro a mi tía?", False),
        ("Pratico piano com minha querida tia", "Qual presente devo comprar para minha tia?", False),
        ("Alex organizes piano rehearsals", "Can we talk about my piano rehearsals?", True),
    ]
    for claim, query, expected in r12_topics:
        assert meaningful_topic_overlap(query, claim) is expected, (claim, query)


def test_r13_handoff_sources_language_and_voice_loop_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regression checks for all Wave 1 R13 P1 and P2 findings."""
    import base64
    import io
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime, timedelta
    from threading import Event

    import pymupdf
    from PIL import Image, ImageDraw

    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy import database as db_mod
    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.research import ResearchKB
    from therapy.knowledge.user_model import meaningful_topic_overlap
    from therapy.memory.store import (
        AnswerMembershipConflict,
        StaleTranscriptGenerationError,
    )

    # 1. R13 P1 #1: Handoff guard catches writes after confirm_responder_handoff AND
    #    releases BEGIN IMMEDIATE before awaiting provider network I/O.
    def _run_handoff_case(action: str) -> None:
        root = tmp_path / f"handoff-{action}"
        root.mkdir()
        data = DataSovereignty(root)
        sid = data.store.create_session()
        marker = "Make a green garden bench"
        node_id = data.model.add_user_statement("thread", marker)
        assert node_id is not None
        snap = data.export_snapshot() if action == "restore" else None
        seen_notes: list[bool] = []

        class _CaptureResponder:
            async def respond(
                self, text: str, context: TurnContext, **_kwargs: object
            ) -> str:
                del text
                seen_notes.append(marker in (context["note"] or ""))
                return "Okay."

        assembler = ContextAssembler(
            data.model, data.store, embedder=SemanticEmbedder()
        )
        svc = TextTurnService(
            store=data.store,
            model=data.model,
            context=assembler,
            responder=_CaptureResponder(),
        )
        orig_confirm = data.store.confirm_responder_handoff

        def _mutate_after_confirm(s: str, g: str) -> tuple[str, int, int]:
            res = orig_confirm(s, g)
            if action == "edit":
                assert data.model.edit_node(
                    node_id, statement="Start a watercolor sketchbook"
                )
            elif action == "revalidate":
                assert data.model.revalidate_stale(
                    datetime.now(UTC) + timedelta(days=90)
                )
            elif action == "delete-node":
                assert data.model.delete_node(node_id)
            elif action == "delete-session":
                assert data.store.delete_session(sid, mode="remove_derived")
            elif action == "restore":
                assert snap is not None
                data.restore_snapshot(snap)
            return res

        with monkeypatch.context() as mp:
            mp.setattr(data.store, "confirm_responder_handoff", _mutate_after_confirm)
            if action == "delete-session":
                with pytest.raises(AnswerMembershipConflict):
                    asyncio.run(
                        svc.turn("Let's plan the garden bench.", "en", session_id=sid)
                    )
                assert seen_notes == []
            elif action == "restore":
                with pytest.raises(StaleTranscriptGenerationError):
                    asyncio.run(
                        svc.turn("Let's plan the garden bench.", "en", session_id=sid)
                    )
                assert seen_notes == []
            else:
                asyncio.run(
                    svc.turn("Let's plan the garden bench.", "en", session_id=sid)
                )
                assert seen_notes == [False], (action, seen_notes)

    for handoff_action in ("edit", "revalidate", "delete-node", "delete-session", "restore"):
        _run_handoff_case(handoff_action)

    # Verify BEGIN IMMEDIATE is released BEFORE awaiting provider network I/O.
    io_root = tmp_path / "handoff-nonblocking"
    io_root.mkdir()
    io_data = DataSovereignty(io_root)
    io_sid = io_data.store.create_session()
    io_node = io_data.model.add_user_statement("thread", "Build a bird house")
    assert io_node is not None
    payload_accepted = Event()
    writer_committed = Event()

    class _SlowProviderResponder:
        async def respond(
            self, text: str, context: TurnContext, **_kwargs: object
        ) -> str:
            del text, context
            payload_accepted.set()
            # Provider I/O wait: concurrent owner write must commit without blocking on us.
            assert await asyncio.to_thread(writer_committed.wait, 5.0)
            return "Done."

    io_svc = TextTurnService(
        store=io_data.store,
        model=io_data.model,
        context=ContextAssembler(
            io_data.model, io_data.store, embedder=SemanticEmbedder()
        ),
        responder=_SlowProviderResponder(),
    )

    def _concurrent_writer() -> None:
        assert payload_accepted.wait(5.0)
        assert io_data.model.edit_node(io_node, statement="Paint a wooden shed")
        writer_committed.set()

    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(_concurrent_writer)
        res = asyncio.run(io_svc.turn("Bird house ideas?", "en", session_id=io_sid))
        fut.result(timeout=5.0)
    assert res.reply == "Done."
    updated = io_data.model.get_node(io_node)
    assert updated is not None
    assert updated["statement"] == "Paint a wooden shed"

    # 2. R13 P1 #2, #5, #6 & P2 #10: Generated PDF page heading, inline-image mixed PDF,
    #    standalone/consecutive HTML headings, and reindex with active never_store anchor.
    src_root = tmp_path / "sources"
    src_root.mkdir()
    src_data = DataSovereignty(src_root)
    kb = ResearchKB(src_root, embedder=SemanticEmbedder())
    # P2 #10: never_store anchor saved BEFORE ingest must not break search.
    prev_anchor = src_data.model.preview_boundary("never_store", "anchor")
    src_data.model.add_boundary("never_store", "anchor", expected_total=prev_anchor["total"])
    html_clean = b"<html><body><p>Planning a garden checklist.</p></body></html>"
    kb.ingest_bytes(html_clean, "garden.html", "text/html")
    hits = kb.query("planning checklist")
    assert any("garden checklist" in str(h).lower() for h in hits), hits

    # P1 #2: generated "## Page 1" heading in PDF must not match never_store page.
    pdf_root = tmp_path / "pdf-page"
    pdf_root.mkdir()
    pdf_data = DataSovereignty(pdf_root)
    pdf_kb = ResearchKB(pdf_root, embedder=SemanticEmbedder())
    with pymupdf.open() as doc_pdf:
        p = doc_pdf.new_page()
        p.insert_text((72, 72), "The garden needs more sunlight.")  # pyright: ignore[reportUnknownMemberType]
        pdf_bytes = bytes(doc_pdf.tobytes())  # pyright: ignore[reportUnknownMemberType]
    pdf_kb.ingest_bytes(pdf_bytes, "sunlight.pdf", "application/pdf")
    prev_page = pdf_data.model.preview_boundary("never_store", "page")
    assert prev_page["research_documents"] == 0
    assert pdf_data.model.add_boundary("never_store", "page", expected_total=prev_page["total"])["research_documents_removed"] == 0

    # P1 #6: trailing and consecutive HTML headings match never_store cobalt.
    for tag, markup in (
        ("trailing", "<p>The garden needs sunlight.</p><h2>Cobalt</h2>"),
        ("consecutive", "<h1>Cobalt</h1><h2>Plants</h2><p>The garden needs sunlight.</p>"),
    ):
        h_root = tmp_path / f"html-{tag}"
        h_root.mkdir()
        h_data = DataSovereignty(h_root)
        h_kb = ResearchKB(h_root, embedder=SemanticEmbedder())
        h_kb.ingest_bytes(
            f"<html><body>{markup}</body></html>".encode(), "garden.html", "text/html"
        )
        h_prev = h_data.model.preview_boundary("never_store", "cobalt")
        assert h_prev["research_documents"] == 1
        assert h_data.model.add_boundary("never_store", "cobalt", expected_total=h_prev["total"])["research_documents_removed"] == 1

    # P1 #5: mixed PDF with displayed inline image (empty get_images(), non-empty get_image_info()).
    img = Image.new("L", (400, 120), 255)
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "COBALT", fill=0)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    inline_data = base64.a85encode(zlib.compress(img.tobytes())) + b"~>"
    with pymupdf.open() as mpdf:
        mpage = mpdf.new_page(width=860, height=400)
        mpage.insert_text(  # pyright: ignore[reportUnknownMemberType]
            (30, 205),
            "This caption describes the garden picture printed on this page.",
            fontsize=14,
        )
        ref = cast(list[int], mpage.get_contents())[0]
        ops = cast(bytes, mpdf.xref_stream(ref)) + (  # pyright: ignore[reportUnknownMemberType]
            f"\nq 810 0 0 114 25 240 cm\nBI /W {img.width} /H {img.height} "
            "/BPC 8 /CS /G /F [/ASCII85Decode /FlateDecode] ID\n"
        ).encode() + inline_data + b"\nEI\nQ\n"
        mpdf.update_stream(ref, ops)  # pyright: ignore[reportUnknownMemberType]
        mixed_pdf = bytes(mpdf.tobytes(deflate=True))  # pyright: ignore[reportUnknownMemberType]
    with pymupdf.open(stream=mixed_pdf, filetype="pdf") as check_pdf:
        assert len(cast(list[object], check_pdf[0].get_image_info())) == 1  # pyright: ignore[reportUnknownMemberType]
        assert not cast(list[object], check_pdf[0].get_images())
    mix_root = tmp_path / "inline-pdf"
    mix_root.mkdir()
    mix_data = DataSovereignty(mix_root)
    mix_kb = ResearchKB(mix_root, embedder=SemanticEmbedder())
    mix_kb.ingest_bytes(mixed_pdf, "guide.pdf", "application/pdf")
    mix_prev = mix_data.model.preview_boundary("never_store", "cobalt")
    assert mix_prev["research_documents"] == 1
    assert mix_data.model.add_boundary("never_store", "cobalt", expected_total=mix_prev["total"])["research_documents_removed"] == 1

    # 3. R13 P1 #3 & #4: Retained-doc original-text cache survives restore offline, and
    #    stale pre-v2 cache refreshes from preserved source bytes on upgrade.
    ret_root = tmp_path / "retained-cache"
    ret_root.mkdir()
    ret_data = DataSovereignty(ret_root)
    ret_kb = ResearchKB(ret_root, embedder=SemanticEmbedder())
    ret_doc = int(ret_kb.ingest_bytes(png_bytes, "scan.png", "image/png")["document_id"])
    ret_detail = ret_kb.document(ret_doc)
    assert ret_detail is not None
    for block in cast(list[dict[str, object]], ret_detail["blocks"]):
        assert ret_kb.correct_block(ret_doc, str(block["anchor"]), "A guide for the garden.")
    ret_snap = ret_data.export_snapshot()
    ret_texts = cast(dict[str, str], ret_snap["research_original_texts"])
    assert "cobalt" in ret_texts[str(ret_doc)].lower()
    prev_orchid = ret_data.model.preview_boundary("never_store", "orchid")
    ret_data.model.add_boundary("never_store", "orchid", expected_total=prev_orchid["total"])
    empty_tess = tmp_path / "empty-tess"
    empty_tess.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("TESSDATA_PREFIX", str(empty_tess))
        ret_data.restore_snapshot(ret_snap)
        post_export = ret_data.export_snapshot()
        assert post_export["research_original_texts"] == ret_snap["research_original_texts"]
        ret_prev = ret_data.model.preview_boundary("never_store", "cobalt")
        assert ret_prev["research_documents"] == 1
        assert ret_data.model.add_boundary("never_store", "cobalt", expected_total=ret_prev["total"])["research_documents_removed"] == 1

    upg_root = tmp_path / "upgrade-v1"
    upg_root.mkdir()
    upg_data = DataSovereignty(upg_root)
    upg_kb = ResearchKB(upg_root, embedder=SemanticEmbedder())
    upg_raw = b"<html><body><div>cobalt</div><p>The garden needs sunlight.</p></body></html>"
    upg_doc = int(upg_kb.ingest_bytes(upg_raw, "garden.html", "text/html")["document_id"])
    with upg_data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        with conn:
            conn.execute(
                "UPDATE research_original_text SET text = 'The garden needs sunlight.', "
                "extractor_version = 1 WHERE doc_id = ?",
                (upg_doc,),
            )
            conn.execute(
                "DELETE FROM research_blocks WHERE doc_id = ? AND text LIKE '%cobalt%'",
                (upg_doc,),
            )
    upg_prev = upg_data.model.preview_boundary("never_store", "cobalt")
    assert upg_prev["research_documents"] == 1
    assert upg_data.model.add_boundary("never_store", "cobalt", expected_total=upg_prev["total"])["research_documents_removed"] == 1

    # 4. R13 P1 #7, #8, #9 & P2 #12: Multiword swapped objects, PT feminine article,
    #    role-in-claim inversion, article-led companions, lowercase name, specific Minecraft.
    def _ins13(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "13",
            "delivery_token": "tok-r13",
            "claim_kind": "node",
            "claim_id": 13,
            "reflection": f"Notice: {claim}",
        }

    r13_consent = [
        ("Enjoys oil painting and teaches watercolor painting", "You enjoy watercolor painting and teach oil painting. Is that right?", False),
        ("Disfrutas la acuarela sobre papel y enseñas óleo sobre papel", "Disfrutas el óleo sobre papel y enseñas acuarela sobre papel. ¿Es correcto?", False),
        ("Gosta de aquarela em papel e ensina óleo em papel", "Você gosta de óleo em papel e ensina aquarela em papel. Entendi direito?", False),
        ("Enjoys oil painting and teaches watercolor painting", "You enjoy oil painting and teach watercolor painting. Is that right?", True),
        ("Disfrutas la acuarela sobre papel y enseñas óleo sobre papel", "Disfrutas la acuarela sobre papel y enseñas óleo sobre papel. ¿Es correcto?", True),
        ("Gosta de aquarela em papel e ensina óleo em papel", "Você gosta de aquarela em papel e ensina óleo em papel. Entendi direito?", True),
        ("Aprendendo francês", "A sua professora está aprendendo francês. Entendi direito?", False),
        ("Learning French with your teacher", "Your teacher is learning French with you. Is that right?", False),
        ("Learning French with your teacher", "You are learning French with your teacher. Is that right?", True),
    ]
    for claim, reply, expected in r13_consent:
        assert reflection_surfaced_in_reply(reply, _ins13(claim)) is expected, (claim, reply)

    r13_topics = [
        ("Minecraft calms me after rehearsals", "Can we talk about Minecraft builds?", True),
        ("Minecraft calma mis nervios", "¿Podemos hablar de los mapas de Minecraft?", True),
        ("Minecraft acalma meus nervos", "Podemos falar dos mapas de Minecraft?", True),
        ("I practice piano with an older aunt", "What gift should I buy my aunt?", False),
        ("Practico piano con una querida tía", "¿Qué regalo le compro a mi tía?", False),
        ("Pratico piano com uma querida tia", "Qual presente devo comprar para minha tia?", False),
        ("alex organizes piano rehearsals", "what gift should i buy alex?", False),
    ]
    for claim, query, expected in r13_topics:
        assert meaningful_topic_overlap(query, claim) is expected, (claim, query)

    # 5. R13 P2 #11: Verify zero on-loop database.owner_memory_revision calls during Pipecat turns.
    from collections.abc import Awaitable

    from tests.suites.integration import test_voice_turn_pipeline as voice_mod
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as pipe_mod

    loop_hits: list[str] = []
    orig_db_rev = db_mod.owner_memory_revision

    def _spy_rev(conn: object) -> tuple[str, int, int]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            loop_hits.append("on_loop")
        return orig_db_rev(conn)  # type: ignore[arg-type]

    v_root = tmp_path / "voice-loop"
    v_root.mkdir()
    v_data = DataSovereignty(v_root)
    v_sid = v_data.store.create_session()
    v_data.model.add_user_statement("goal", "Plant orange tulips in the garden")
    v_assembler = ContextAssembler(
        v_data.model, v_data.store, embedder=SemanticEmbedder()
    )

    def _make_assembler(*_args: object, **_kwargs: object) -> ContextAssembler:
        return v_assembler

    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(v_root))
        mp.setenv("THERAPY_TEST_MODE", "1")
        mp.setattr(db_mod, "owner_memory_revision", _spy_rev)
        mp.setattr(pipe_mod, "ContextAssembler", _make_assembler)
        mp.setattr(
            pipe_mod,
            "SmallWebRTCTransport",
            voice_mod._RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        )

        async def _send_typed(
            handler: Callable[[object, dict[str, object], str], Awaitable[None]],
            transport: object,
        ) -> None:
            await handler(
                transport,
                {"type": "user_text", "text": "Please answer my garden question."},
                "test-client",
            )
            await voice_mod._until(  # pyright: ignore[reportPrivateUsage]
                lambda: any(
                    t["role"] == "assistant"
                    for t in v_data.store.session_turns(v_sid)
                ),
                "assistant reply stored",
                8,
            )

        with finalizing_runner(12) as runner:
            voice_mod._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _send_typed, new_session=False, resume_session_id=v_sid, runner=runner
            )
    assert loop_hits == [], loop_hits


def test_r14_dispatch_concurrency_sources_formats_and_language_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regression checks for all Wave 1 R14 P1 and P2 findings."""
    import base64
    import io
    import time
    import zlib
    from collections.abc import Awaitable
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event, Timer

    import httpx
    import pymupdf
    from PIL import Image, ImageDraw

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue import text_turn as tt_mod
    from therapy.dialogue.text_turn import (
        TextTurnService,
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.research import ResearchKB
    from therapy.knowledge.research_ingest import ERASURE_TEXT_VERSION
    from therapy.knowledge.user_model import (
        BoundaryEvaluationUnavailableError,
        meaningful_topic_overlap,
    )
    from therapy.observability import telemetry
    from therapy.server import app as server_app

    # 1. R14 P1 #2: Two concurrent HTTP turns on the same event loop must not deadlock on
    #    hold_responder_handoff vs accept_http_turn (both return 200 promptly).
    d_http = tmp_path / "r14-http-concurrent"
    d_http.mkdir()
    with monkeypatch.context() as mp:
        _reset_app_singletons()
        mp.setenv("THERAPY_DATA_DIR", str(d_http))
        data_h = DataSovereignty(d_http, model=server_app._model())  # pyright: ignore[reportPrivateUsage]
        s1 = data_h.store.create_session()
        s2 = data_h.store.create_session()

        class _MinCtx:
            def assemble(self, *_a: object, **_kw: object) -> TurnContext:
                return _empty_turn_context()

        class _OkResp:
            async def respond(
                self, text: str, context: TurnContext, **_kw: object
            ) -> str:
                del text, context
                return "Okay."

        svc_h = TextTurnService(
            store=data_h.store,
            model=data_h.model,
            context=_MinCtx(),  # type: ignore[arg-type]
            responder=_OkResp(),
        )
        assert server_app._model() is svc_h.model  # pyright: ignore[reportPrivateUsage]
        mp.setattr(server_app, "_text_turn_service", lambda: svc_h)
        mp.setattr(server_app, "_prewarm_done", True)
        orig_hold = data_h.store.hold_responder_handoff

        async def _run_concurrent() -> list[int]:
            wake = asyncio.Event()
            before_turn = asyncio.Event()
            loop = asyncio.get_running_loop()
            actual_turn = svc_h.turn
            calls = 0

            async def _sched(*args: object, **kwargs: object) -> object:
                if kwargs.get("session_id") == s2:
                    before_turn.set()
                    await wake.wait()
                else:
                    await before_turn.wait()
                return await actual_turn(*args, **kwargs)  # type: ignore[arg-type]

            @contextmanager
            def _observe(s: str, g: str) -> Generator[tuple[str, int, int], None, None]:
                nonlocal calls
                with orig_hold(s, g) as rev:
                    if s == s1:
                        calls += 1
                        if calls == 2:
                            loop.call_soon_threadsafe(wake.set)
                    yield rev

            mp.setattr(svc_h, "turn", _sched)
            mp.setattr(data_h.store, "hold_responder_handoff", _observe)
            async with httpx.AsyncClient(
                base_url="http://testserver",
                transport=httpx.ASGITransport(
                    app=server_app.app, raise_app_exceptions=False
                ),
            ) as client:
                async def _post(sid_val: str, msg: str) -> int:
                    r = await client.post(
                        "/api/turn",
                        json={"session_id": sid_val, "text": msg, "language": "en"},
                    )
                    if sid_val == s1:
                        wake.set()
                    return r.status_code

                t0 = time.monotonic()
                codes = list(
                    await asyncio.gather(_post(s2, "Second"), _post(s1, "First"))
                )
                assert time.monotonic() - t0 < 5.0
                return codes

        assert asyncio.run(_run_concurrent()) == [200, 200]

    # 2. R14 P2 #13: Cancelling a turn queued behind a busy REALTIME worker returns promptly (< 0.45s).
    d_cancel = tmp_path / "r14-cancel"
    d_cancel.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_cancel))
        data_c = DataSovereignty(d_cancel)
        sid_c = data_c.store.create_session()
        used_c: list[bool] = []

        class _NeverResp:
            async def respond(
                self, text: str, context: TurnContext, **_kw: object
            ) -> str:
                del text, context
                used_c.append(True)
                return "Okay."

        class _MinCtx2:
            def assemble(self, *_a: object, **_kw: object) -> TurnContext:
                return _empty_turn_context()

        svc_c = TextTurnService(
            store=data_c.store,
            model=data_c.model,
            context=_MinCtx2(),  # type: ignore[arg-type]
            responder=_NeverResp(),
        )
        keep_busy = Event()
        queued = Event()
        orig_exec = telemetry.executor_for
        orig_run = tt_mod.run_in_thread
        with ThreadPoolExecutor(1) as single_rt:
            def _select_exec(kind: telemetry.WorkloadClass) -> ThreadPoolExecutor:
                return (
                    single_rt
                    if kind == telemetry.WorkloadClass.REALTIME
                    else orig_exec(kind)
                )

            mp.setattr(telemetry, "executor_for", _select_exec)

            async def _obs_run(
                lane: telemetry.WorkloadClass, fn: object, *a: object, **kw: object
            ) -> object:
                if getattr(fn, "__name__", "") == "_hold_handoff":
                    single_rt.submit(keep_busy.wait, 4.0)
                    queued.set()
                return await orig_run(lane, fn, *a, **kw)  # type: ignore[arg-type]

            mp.setattr(tt_mod, "run_in_thread", _obs_run)

            async def _cancel_queued() -> None:
                task = asyncio.create_task(svc_c.turn("Hello", "en", session_id=sid_c))
                assert await asyncio.to_thread(queued.wait, 4.0)
                timer = Timer(0.8, keep_busy.set)
                timer.start()
                try:
                    t0 = time.monotonic()
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert time.monotonic() - t0 < 0.45
                    assert not used_c
                finally:
                    keep_busy.set()
                    timer.cancel()

            asyncio.run(_cancel_queued())

    # 3. R14 P1 #7: Inline PDF image alongside an unused XObject resource still triggers OCR.
    img = Image.new("L", (400, 120), 255)
    ImageDraw.Draw(img).text((20, 40), "COBALT", fill=0)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    inline_data = base64.a85encode(zlib.compress(img.tobytes())) + b"~>"
    with pymupdf.open() as mpdf:
        mpage = mpdf.new_page(width=860, height=400)
        logo = io.BytesIO()
        Image.new("RGB", (40, 30), "white").save(logo, format="PNG")
        mpage.insert_image(pymupdf.Rect(5, 5, 45, 35), stream=logo.getvalue())  # pyright: ignore[reportUnknownMemberType]
        mpdf.update_stream(cast(list[int], mpage.get_contents())[0], b"")  # pyright: ignore[reportUnknownMemberType]
        mpage.insert_text(  # pyright: ignore[reportUnknownMemberType]
            (30, 205),
            "This caption describes the garden picture printed on this page.",
            fontsize=14,
        )
        ref = cast(list[int], mpage.get_contents())[-1]
        ops = cast(bytes, mpdf.xref_stream(ref)) + (  # pyright: ignore[reportUnknownMemberType]
            f"\nq 810 0 0 114 25 240 cm\nBI /W {img.width} /H {img.height} "
            "/BPC 8 /CS /G /F [/ASCII85Decode /FlateDecode] ID\n"
        ).encode() + inline_data + b"\nEI\nQ\n"
        mpdf.update_stream(ref, ops)  # pyright: ignore[reportUnknownMemberType]
        inline_unused_pdf = bytes(mpdf.tobytes(deflate=True))  # pyright: ignore[reportUnknownMemberType]

    d_pdf = tmp_path / "r14-inline-unused"
    d_pdf.mkdir()
    data_pdf = DataSovereignty(d_pdf)
    kb_pdf = ResearchKB(d_pdf, embedder=SemanticEmbedder())
    kb_pdf.ingest_bytes(inline_unused_pdf, "guide.pdf", "application/pdf")
    prev_pdf = data_pdf.model.preview_boundary("never_store", "cobalt")
    assert prev_pdf["research_documents"] == 1
    assert data_pdf.model.add_boundary("never_store", "cobalt", expected_total=prev_pdf["total"])["research_documents_removed"] == 1

    # 4. R14 P1 #8: Multipage TIFF matches text on page 2.
    garden_img = Image.new("RGB", (400, 120), "white")
    ImageDraw.Draw(garden_img).text((20, 40), "Garden sunlight", fill="black")
    tiff_buf = io.BytesIO()
    garden_img.save(tiff_buf, format="TIFF", save_all=True, append_images=[img.convert("RGB")])
    tiff_bytes = tiff_buf.getvalue()
    d_tiff = tmp_path / "r14-tiff"
    d_tiff.mkdir()
    data_tiff = DataSovereignty(d_tiff)
    kb_tiff = ResearchKB(d_tiff, embedder=SemanticEmbedder())
    kb_tiff.ingest_bytes(tiff_bytes, "scan.tiff", "image/tiff")
    prev_tiff = data_tiff.model.preview_boundary("never_store", "cobalt")
    assert prev_tiff["research_documents"] == 1
    assert data_tiff.model.add_boundary("never_store", "cobalt", expected_total=prev_tiff["total"])["research_documents_removed"] == 1

    # 5. R14 P1 #11 & #12: Literal "## Page 7" / "<!-- anchor:cobalt -->" after block correction,
    #    and trailing Markdown heading "## Cobalt".
    for label, raw_bytes, fname, mtype, term, correct in (
        ("md-tail", b"# Growth\n\nA garden checklist.\n\n## Cobalt\n", "guide.md", "text/markdown", "cobalt", False),
        ("lit-page", b"## Page 7", "guide.txt", "text/plain", "page", True),
        ("lit-anchor", b"<!-- anchor:cobalt -->", "guide.txt", "text/plain", "cobalt", True),
    ):
        d_lit = tmp_path / f"r14-{label}"
        d_lit.mkdir()
        data_lit = DataSovereignty(d_lit)
        kb_lit = ResearchKB(d_lit, embedder=SemanticEmbedder())
        doc_id = int(kb_lit.ingest_bytes(raw_bytes, fname, mtype)["document_id"])
        if correct:
            detail = kb_lit.document(doc_id)
            assert detail is not None
            for blk in cast(list[dict[str, object]], detail["blocks"]):
                assert kb_lit.correct_block(doc_id, str(blk["anchor"]), "A garden checklist.")
        prev_lit = data_lit.model.preview_boundary("never_store", term)
        assert prev_lit["research_documents"] == 1, label
        assert data_lit.model.add_boundary("never_store", term, expected_total=prev_lit["total"])["research_documents_removed"] == 1

    # 6. R14 P1 #4, #5 & #6: Offline export never promotes stale v1 cache to current version,
    #    live offline preview/apply fails closed on stale unevaluable PDF, and online restore of a
    #    legacy cache-free backup persists extracted original text for subsequent offline purge.
    empty_tess = tmp_path / "r14-empty-tess"
    empty_tess.mkdir()
    d_stale = tmp_path / "r14-stale-pdf"
    d_stale.mkdir()
    data_st = DataSovereignty(d_stale)
    kb_st = ResearchKB(d_stale, embedder=SemanticEmbedder())
    st_doc = int(kb_st.ingest_bytes(inline_unused_pdf, "guide.pdf", "application/pdf")["document_id"])
    with data_st.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        with conn:
            conn.execute(
                "UPDATE research_original_text SET text = 'Caption only.', extractor_version = 1 WHERE doc_id = ?",
                (st_doc,),
            )
            conn.execute("DELETE FROM research_blocks WHERE doc_id = ? AND text LIKE '%cobalt%'", (st_doc,))
            conn.execute(
                "UPDATE research_blocks SET text = 'Caption only.' WHERE doc_id = ?",
                (st_doc,),
            )
    with monkeypatch.context() as mp:
        mp.setenv("TESSDATA_PREFIX", str(empty_tess))
        # P1 #5: live preview/apply refuses to return 0 when stale original cannot be evaluated offline.
        with pytest.raises(BoundaryEvaluationUnavailableError):
            data_st.model.preview_boundary("never_store", "cobalt")
        with pytest.raises(BoundaryEvaluationUnavailableError):
            data_st.model.add_boundary("never_store", "cobalt")
        assert data_st.model.boundaries() == []
        # P1 #4: offline export keeps version 1 (does not promote incomplete cache).
        offline_snap = data_st.export_snapshot()
        assert int(cast(int, offline_snap["research_original_texts_version"])) < ERASURE_TEXT_VERSION
    # Back online: purge live doc, restore offline export -> re-extracts and purges cobalt!
    prev_on = data_st.model.preview_boundary("never_store", "cobalt")
    assert prev_on["research_documents"] == 1
    data_st.model.add_boundary("never_store", "cobalt", expected_total=prev_on["total"])
    data_st.restore_snapshot(offline_snap)
    assert kb_st.export_all()["documents"] == []

    # P1 #6: online restore of legacy cache-free backup populates research_original_text for offline purge.
    d_leg = tmp_path / "r14-legacy-online"
    d_leg.mkdir()
    data_leg = DataSovereignty(d_leg)
    kb_leg = ResearchKB(d_leg, embedder=SemanticEmbedder())
    leg_doc = int(kb_leg.ingest_bytes(png_bytes, "scan.png", "image/png")["document_id"])
    leg_det = kb_leg.document(leg_doc)
    assert leg_det is not None
    for blk in cast(list[dict[str, object]], leg_det["blocks"]):
        assert kb_leg.correct_block(leg_doc, str(blk["anchor"]), "Plant more tulips.")
    leg_snap = data_leg.export_snapshot()
    leg_snap.pop("research_original_texts", None)
    leg_snap.pop("research_original_texts_version", None)
    leg_snap.pop("research_original_text_versions", None)
    prev_orc = data_leg.model.preview_boundary("never_store", "orchid")
    data_leg.model.add_boundary("never_store", "orchid", expected_total=prev_orc["total"])
    data_leg.restore_snapshot(leg_snap)
    with monkeypatch.context() as mp:
        mp.setenv("TESSDATA_PREFIX", str(empty_tess))
        prev_off = data_leg.model.preview_boundary("never_store", "cobalt")
        assert prev_off["research_documents"] == 1
        assert data_leg.model.add_boundary("never_store", "cobalt", expected_total=prev_off["total"])["research_documents_removed"] == 1

    # 7. R14 P1 #9, #10 & P2 #14: Direct-object role inversion, train-ticket for Alex, direct Minecraft questions.
    def _ins14(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "14",
            "delivery_token": "tok-r14",
            "claim_kind": "node",
            "claim_id": 14,
            "reflection": f"Notice: {claim}",
        }

    assert reflection_surfaced_in_reply("Your brother is teaching you French. Is that right?", _ins14("Teaching your brother French")) is False
    assert reflection_surfaced_in_reply("You are teaching your brother French. Is that right?", _ins14("Teaching your brother French")) is True
    for claim, query, expected in (
        ("Alex organizes piano rehearsals", "Can we talk about booking a train ticket for Alex?", False),
        ("Alex organiza ensayos de piano", "¿Podemos hablar de los billetes de tren para Alex?", False),
        ("Alex organiza ensaios de piano", "Podemos falar dos bilhetes de trem para Alex?", False),
        ("Minecraft calms me after rehearsals", "How can I improve my Minecraft builds?", True),
        ("Minecraft calma mis nervios", "¿Cómo puedo mejorar mis mapas de Minecraft?", True),
        ("Minecraft acalma meus nervos", "Como posso melhorar meus mapas de Minecraft?", True),
    ):
        assert meaningful_topic_overlap(query, claim) is expected, (claim, query)

    # 8. R14 P1 #1: Pipecat ordinary dispatch strips memory edited after _validate_request_memory returns.
    from tests.suites.integration import (
        test_memory_recall_stays_off_the_event_loop as recall_mod,
    )
    from tests.suites.integration import test_voice_turn_pipeline as voice_mod
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as pipe_mod

    d_v = tmp_path / "r14-voice-handoff"
    d_v.mkdir()
    data_v = DataSovereignty(d_v)
    sid_v = data_v.store.create_session()
    goal_v = "Plant orange tulips in the garden"
    node_v = data_v.model.add_user_statement("goal", goal_v)
    assert node_v is not None
    words_v = "Please answer my garden question."
    asm_v = ContextAssembler(data_v.model, data_v.store, embedder=SemanticEmbedder())
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_v))
        mp.setenv("THERAPY_TEST_MODE", "1")

        def _make_asm(*_a: object, **_kw: object) -> ContextAssembler:
            return asm_v

        mp.setattr(pipe_mod, "ContextAssembler", _make_asm)
        mp.setattr(
            pipe_mod,
            "SmallWebRTCTransport",
            voice_mod._RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        )
        ordinary_msgs = recall_mod._first_reply_messages(mp)  # pyright: ignore[reportPrivateUsage]
        edited_after_validate: list[bool] = []
        orig_pipe_run = pipe_mod.run_in_thread

        async def _mutate_after_validate(
            lane: telemetry.WorkloadClass, fn: object, *a: object, **kw: object
        ) -> object:
            res: object = cast(object, await orig_pipe_run(lane, fn, *a, **kw))  # type: ignore[arg-type]
            if (
                getattr(fn, "__name__", "") == "_memory_privacy_revision"
                and not edited_after_validate
                and any(
                    t["role"] == "user" for t in data_v.store.session_turns(sid_v)
                )
            ):
                edited_after_validate.append(True)
                assert await asyncio.to_thread(
                    data_v.model.delete_node, node_v
                )
            return res

        mp.setattr(pipe_mod, "run_in_thread", _mutate_after_validate)

        def _has_target_words(ms: list[object]) -> bool:
            return any(
                isinstance(m, dict)
                and cast(dict[str, object], m).get("role") == "user"
                and cast(dict[str, object], m).get("content") == words_v
                for m in ms
            )

        async def _send_v(
            handler: Callable[[object, dict[str, object], str], Awaitable[None]],
            transport: object,
        ) -> None:
            await handler(transport, {"type": "user_text", "text": words_v}, "client")
            await voice_mod._until(  # pyright: ignore[reportPrivateUsage]
                lambda: any(_has_target_words(ms) for ms in ordinary_msgs),
                "provider saw question",
                8,
            )

        with finalizing_runner(12) as runner_v:
            voice_mod._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _send_v, new_session=False, resume_session_id=sid_v, runner=runner_v
            )
        target_msgs = [ms for ms in ordinary_msgs if _has_target_words(ms)]
        assert edited_after_validate == [True]
        assert target_msgs
        assert goal_v not in str(recall_mod._memory_notes(target_msgs[0]))  # pyright: ignore[reportPrivateUsage]


def test_r15_erasure_binding_roles_cancellation_html_history_and_offline_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regression checks for Wave 1 R15 P1 and P2 findings."""
    import sqlite3
    import time
    from threading import Event, Timer

    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import (
        TextTurnService,
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.knowledge.research import ResearchKB
    from therapy.knowledge.research_ingest import extract_source
    from therapy.knowledge.user_model import (
        BoundaryPreviewMismatch,
        meaningful_topic_overlap,
    )

    # 1. R15 P1 #1: add_boundary rejects when a new uploaded original replaces a previewed memory
    #    with unchanged total == 1 (binding expected_research_documents & expected_research_document_ids).
    d1 = tmp_path / "r15-erase-bind"
    d1.mkdir()
    data1 = DataSovereignty(d1)
    kb1 = ResearchKB(d1, embedder=SemanticEmbedder())
    node1 = data1.model.add_user_statement("goal", "Study cobalt paints")
    assert node1 is not None
    prev1 = data1.model.preview_boundary("never_store", "cobalt")
    assert prev1["total"] == 1
    assert prev1["research_documents"] == 0
    assert prev1["research_document_ids"] == []
    assert data1.model.delete_node(node1)
    kb1.ingest_bytes(b"My cobalt planting worksheet.", "worksheet.txt", "text/plain")
    with pytest.raises(BoundaryPreviewMismatch) as exc_info:
        data1.model.add_boundary(
            "never_store",
            "cobalt",
            expected_total=prev1["total"],
            expected_research_documents=prev1["research_documents"],
            expected_research_document_ids=prev1["research_document_ids"],
        )
    assert exc_info.value.preview["research_documents"] == 1
    assert len(cast(list[object], kb1.export_all()["documents"])) == 1

    # 2. R15 P1 #2 & P2 #8: Reverse teacher/learner role swaps in EN/ES/PT, grounded older-brother
    #    family claims, and direct Minecraft questions with helps/ayuda/ajuda paraphrases.
    def _ins15(claim: str) -> DeliveredInsight:
        return {
            "insight_id": "15",
            "delivery_token": "tok-r15",
            "claim_kind": "node",
            "claim_id": 15,
            "reflection": f"Notice: {claim}",
        }

    for claim, reply, expected in (
        ("Your brother is teaching you French", "You are teaching your brother French. Is that right?", False),
        ("Tu hermano te enseña francés", "Enseñas francés a tu hermano. ¿Es correcto?", False),
        ("Seu irmão ensina francês para você", "Você ensina francês para seu irmão. Entendi direito?", False),
        ("Your brother is teaching you French", "Your brother is teaching you French. Is that right?", True),
        ("Tu hermano te enseña francés", "Tu hermano te enseña francés. ¿Es correcto?", True),
        ("Seu irmão ensina francês para você", "Seu irmão ensina francês para você. Entendi direito?", True),
        ("Your older brother is teaching you French", "Your older brother is teaching you French. Is that right?", True),
        ("Tu hermano mayor te enseña francés", "Tu hermano mayor te enseña francés. ¿Es correcto?", True),
        ("Seu irmão mais velho ensina francês para você", "Seu irmão mais velho ensina francês para você. Entendi direito?", True),
    ):
        assert reflection_surfaced_in_reply(reply, _ins15(claim)) is expected, (claim, reply)

    for stmt, query in (
        ("Minecraft helps me unwind", "How can I improve my Minecraft builds?"),
        ("Minecraft me ayuda a relajarme", "¿Cómo puedo mejorar mis mapas de Minecraft?"),
        ("Minecraft me ajuda a relaxar", "Como posso melhorar meus mapas de Minecraft?"),
    ):
        assert meaningful_topic_overlap(query, stmt) is True, (stmt, query)

    # 3. R15 P1 #3: Cancelling during admit_reconnect_answer after SQLite commits but before worker
    #    returns releases and refunds the token immediately with zero responder calls.
    d3 = tmp_path / "r15-cancel-admit"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    sid3 = data3.store.create_session()
    admitted_ev, deliver_ev, done_ev = Event(), Event(), Event()
    captured_ids: list[int] = []
    dispatches3: list[int] = []

    class _MinCtx3:
        def assemble(self, *_a: object, **_kw: object) -> TurnContext:
            return _empty_turn_context()

    class _Reply3:
        async def respond(self, *_a: object, **_kw: object) -> str:
            dispatches3.append(1)
            return "Okay."

    svc3 = TextTurnService(
        store=data3.store,
        model=data3.model,
        context=_MinCtx3(),  # type: ignore[arg-type]
        responder=_Reply3(),
    )
    orig_admit3 = data3.store.admit_reconnect_answer

    def _recording_admit(s: str, i: int, token: str, **kw: object) -> bool:
        acquired = orig_admit3(s, i, token, **kw)  # type: ignore[arg-type]
        if not captured_ids and acquired:
            captured_ids.append(i)
            admitted_ev.set()
            assert deliver_ev.wait(5.0)
            done_ev.set()
        return acquired

    with monkeypatch.context() as mp:
        mp.setattr(data3.store, "admit_reconnect_answer", _recording_admit)

        async def _send_and_cancel() -> None:
            task = asyncio.create_task(svc3.turn("Hello", "en", session_id=sid3))
            assert await asyncio.to_thread(admitted_ev.wait, 5.0)
            task.cancel()
            deliver_ev.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.to_thread(done_ev.wait, 5.0)
            await asyncio.sleep(0.1)

        asyncio.run(_send_and_cancel())
    assert dispatches3 == []
    with sqlite3.connect(data3.db_path) as conn:
        row3 = conn.execute(
            "SELECT reconnect_attempt_count, reconnect_attempt_token FROM turns WHERE id = ?",
            (captured_ids[0],),
        ).fetchone()
    assert row3 == (0, None)
    assert orig_admit3(sid3, captured_ids[0], "retry-tok", hold_seconds=1.0) is True

    # 4. R15 P2 #5: Cancelling while an external SQLite writer holds BEGIN IMMEDIATE returns
    #    promptly (< 0.45s) rather than waiting for the 0.9s writer.
    d5 = tmp_path / "r15-writer-cancel"
    d5.mkdir()
    data5 = DataSovereignty(d5)
    sid5 = data5.store.create_session()
    svc5 = TextTurnService(
        store=data5.store,
        model=data5.model,
        context=_MinCtx3(),  # type: ignore[arg-type]
        responder=_Reply3(),
    )
    lock_conn = sqlite3.connect(
        data5.db_path, isolation_level=None, check_same_thread=False
    )
    orig_hold5 = data5.store.hold_responder_handoff
    hold_entered = Event()

    def _hold_and_signal(s: str, g: str) -> object:
        hold_entered.set()
        return orig_hold5(s, g)

    with monkeypatch.context() as mp:
        mp.setattr(data5.store, "hold_responder_handoff", _hold_and_signal)

        async def _cancel_under_writer() -> None:
            orig_confirm5 = data5.store.confirm_responder_handoff

            def _lock_after_confirm(s: str, g: str) -> tuple[str, int, int]:
                res = orig_confirm5(s, g)
                lock_conn.execute("BEGIN IMMEDIATE")
                return res

            mp.setattr(data5.store, "confirm_responder_handoff", _lock_after_confirm)
            task = asyncio.create_task(svc5.turn("Hello", "en", session_id=sid5))
            assert await asyncio.to_thread(hold_entered.wait, 5.0)
            await asyncio.sleep(0.05)
            timer = Timer(0.8, lambda: lock_conn.execute("ROLLBACK"))
            timer.start()
            try:
                t0 = time.monotonic()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert time.monotonic() - t0 < 0.45
            finally:
                timer.cancel()
                if lock_conn.in_transaction:
                    lock_conn.execute("ROLLBACK")
                lock_conn.close()

        asyncio.run(_cancel_under_writer())

    # 5. R15 P1 #4: HTML <details open><summary>Garden</summary>Cobalt</details> keeps word separation.
    d4 = tmp_path / "r15-html-details"
    d4.mkdir()
    data4 = DataSovereignty(d4)
    kb4 = ResearchKB(d4, embedder=SemanticEmbedder())
    html_raw = b"<html><body><details open><summary>Garden</summary>Cobalt</details></body></html>"
    blocks4 = [b.text for b in extract_source(html_raw, "guide.html", "text/html").blocks]
    assert blocks4 == ["Garden", "Cobalt"]
    kb4.ingest_bytes(html_raw, "guide.html", "text/html")
    prev4 = data4.model.preview_boundary("never_store", "cobalt")
    assert prev4["research_documents"] == 1
    assert data4.model.add_boundary("never_store", "cobalt", expected_total=prev4["total"])["research_documents_removed"] == 1

    # 6. R15 P2 #6: TextTurnService reads history and pending voice off the event loop.
    d6 = tmp_path / "r15-history-offloop"
    d6.mkdir()
    data6 = DataSovereignty(d6)
    sid6 = data6.store.create_session()
    hist_on_loop: list[bool] = []
    orig_hist6 = data6.store.resolved_http_history_with_pending_voice

    def _spy_hist(s: str, tid: int, *, reap_queue_display: bool = True) -> tuple[list[RowDict], bool]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            hist_on_loop.append(False)
        else:
            hist_on_loop.append(True)
        return orig_hist6(s, tid, reap_queue_display=reap_queue_display)

    svc6 = TextTurnService(
        store=data6.store,
        model=data6.model,
        context=_MinCtx3(),  # type: ignore[arg-type]
        responder=_Reply3(),
    )
    with monkeypatch.context() as mp:
        mp.setattr(data6.store, "resolved_http_history_with_pending_voice", _spy_hist)
        assert asyncio.run(svc6.turn("Hello", "en", session_id=sid6)).reply == "Okay."
    assert hist_on_loop == [False]

    # 7. R15 P2 #7: Conclusive filename match ("cobalt.pdf") evaluates cleanly offline without 503.
    d7 = tmp_path / "r15-filename-offline"
    d7.mkdir()
    data7 = DataSovereignty(d7)
    kb7 = ResearchKB(d7, embedder=SemanticEmbedder())
    import pymupdf

    with pymupdf.open() as pdf7:
        p7 = pdf7.new_page()
        p7.insert_text((30, 60), "Garden notes.", fontsize=14)  # pyright: ignore[reportUnknownMemberType]
        raw7 = bytes(pdf7.tobytes())  # pyright: ignore[reportUnknownMemberType]
    doc7 = int(kb7.ingest_bytes(raw7, "cobalt.pdf", "application/pdf")["document_id"])
    with data7.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        with conn:
            conn.execute(
                "UPDATE research_original_text SET text = 'Garden notes.', extractor_version = 1 WHERE doc_id = ?",
                (doc7,),
            )
    empty_tess7 = tmp_path / "r15-empty-tess"
    empty_tess7.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("TESSDATA_PREFIX", str(empty_tess7))
        prev7 = data7.model.preview_boundary("never_store", "cobalt")
        assert prev7["research_documents"] == 1
        rem7 = data7.model.add_boundary("never_store", "cobalt", expected_total=prev7["total"])
        assert rem7["research_documents_removed"] == 1


def test_r16_approval_token_stale_html_regions_roles_and_cleanup_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regressions for all eight R16 release-gate findings."""
    import asyncio
    import base64
    import sqlite3
    from threading import Event
    from typing import cast

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_context import SemanticTestEmbedder
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import (
        TextTurnService,
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    def _make_owner(
        root: Path, mp: pytest.MonkeyPatch
    ) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def _has_bytes(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        exp = cast(dict[str, object], client.get("/api/data/export").json())
        files = cast(list[dict[str, object]], exp["files"])
        in_export = any(
            base64.b64decode(str(f["content_base64"])) == raw for f in files
        )
        docs = cast(
            list[dict[str, object]],
            ResearchKB(root, embedder=SemanticEmbedder()).export_all()["documents"],
        )
        in_lib = any(
            base64.b64decode(str(d["artifact_base64"])) == raw for d in docs
        )
        return in_export, in_lib

    def _apply_with_token(client: HttpTestClient, term: str) -> tuple[int, int]:
        rule = {"kind": "never_store", "value": term}
        prev = cast(
            dict[str, object],
            client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
        )
        resp = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": prev["total"],
                "expected_research_documents": prev["research_documents"],
                "expected_approval_token": prev["approval_token"],
            },
        )
        assert resp.status_code == 200, resp.text
        removed = cast(dict[str, int], resp.json()["removed"])
        return (
            cast(int, prev["research_documents"]),
            int(removed["research_documents_removed"]),
        )

    # 1, 2, 6. Older clients (release-base/R15/R16), restore reusing ID 1, and
    #          derived-replaces-original all return 409 and preserve unapproved data.
    for case in (
        "no-change",
        "release-base",
        "r15-total-only",
        "r16-ids-without-token",
        "upload-swap",
        "restore-swap",
        "derived-replaces-original",
    ):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r16-scope-{case}"
            data, kb, client = _make_owner(root, mp)
            old_raw, new_raw = b"A cobalt worksheet.", b"New cobalt practice sheet."
            old_id = int(
                kb.ingest_bytes(old_raw, "old.txt", "text/plain")["document_id"]
            )
            rule = {"kind": "never_store", "value": "cobalt"}
            before = client.post("/api/graph/boundaries/preview", json=rule).json()[
                "preview"
            ]
            if case == "upload-swap":
                assert kb.delete_document(old_id)
                kb.ingest_bytes(new_raw, "new.txt", "text/plain")
            elif case == "restore-swap":
                other = tmp_path / f"r16-other-{case}"
                other.mkdir()
                ResearchKB(other, embedder=SemanticEmbedder()).ingest_bytes(
                    new_raw, "new.txt", "text/plain"
                )
                data.restore_snapshot(DataSovereignty(other).export_snapshot())
            elif case == "derived-replaces-original":
                assert kb.delete_document(old_id)
                data.model.add_user_statement("goal", "Study cobalt pigments")
            if case == "release-base":
                body: dict[str, object] = dict(rule)
            elif case == "r15-total-only":
                body = {**rule, "expected_total": before["total"]}
            elif case == "r16-ids-without-token":
                body = {
                    **rule,
                    "expected_total": before["total"],
                    "expected_research_documents": before["research_documents"],
                    "expected_research_document_ids": before["research_document_ids"],
                }
            else:
                body = {
                    **rule,
                    "expected_total": before["total"],
                    "expected_research_documents": before["research_documents"],
                    "expected_approval_token": before["approval_token"],
                }
            res = client.post("/api/graph/boundaries", json=body)
            if case == "no-change":
                assert res.status_code == 200
                assert _has_bytes(client, root, old_raw) == (False, False)
            else:
                assert res.status_code == 409, (case, res.status_code, res.text)
                if case in ("release-base", "r15-total-only", "r16-ids-without-token"):
                    assert _has_bytes(client, root, old_raw) == (True, True)
                elif case in ("upload-swap", "restore-swap"):
                    assert _has_bytes(client, root, new_raw) == (True, True)
                else:
                    assert len(data.model.nodes()) == 1

    # 3. Stale v3 HTML cache ("Car"+"pet" -> "Carpet") is revalidated before deletion.
    for term, want in (("carpet", 0), ("pet", 1)):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r16-v3-html-{term}"
            data, kb, client = _make_owner(root, mp)
            raw = (
                b"<html><body><details open><summary>Car</summary>pet</details></body></html>"
            )
            doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
            detail = kb.document(doc_id)
            assert detail is not None
            blocks = cast(list[dict[str, object]], detail["blocks"])
            for blk in blocks:
                assert kb.correct_block(doc_id, str(blk["anchor"]), "Corrected note.")
            with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                with conn:
                    conn.execute(
                        "UPDATE research_original_text SET text = 'Carpet', extractor_version = 3 WHERE doc_id = ?",
                        (doc_id,),
                    )
            assert _apply_with_token(client, term) == (want, want)
            assert _has_bytes(client, root, raw) == (not want, not want)

    # 4. Adjacent HTML block tags (fieldset/form/open details) and visible regions (header/footer/h1 vs style).
    for tag, open_tag in (("fieldset", "fieldset"), ("form", "form"), ("details", "details open")):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r16-adj-{tag}"
            _data, kb, client = _make_owner(root, mp)
            raw = (
                f"<html><body><main>Worksheet</main><{open_tag}>Garden</{tag}><{open_tag}>Cobalt</{tag}></body></html>"
            ).encode()
            kb.ingest_bytes(raw, "worksheet.html", "text/html")
            assert _apply_with_token(client, "cobalt") == (1, 1)
            assert _has_bytes(client, root, raw) == (False, False)
    for tag, want in (("header", 1), ("footer", 1), ("h1", 1), ("style", 0)):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r16-region-{tag}"
            _data, kb, client = _make_owner(root, mp)
            raw = (
                f"<html><body><{tag}>Cobalt</{tag}><main>Garden checklist.</main></body></html>"
            ).encode()
            kb.ingest_bytes(raw, "worksheet.html", "text/html")
            assert _apply_with_token(client, "cobalt") == (want, want)
            assert _has_bytes(client, root, raw) == (not want, not want)

    # 5. Participant-name and age-qualifier swaps are rejected in EN, ES, and PT.
    role_cases = [
        (
            "en",
            "Your friend Alex teaches your friend Sam French",
            "Your friend Sam teaches your friend Alex French",
            "French",
            ". Is that right?",
            "Yes",
        ),
        (
            "en",
            "Your friend Alex teaches your friend Sam French",
            "It sounds like your friend Sam teaches your friend Alex French",
            "French",
            ". Is that right?",
            "Yes",
        ),
        (
            "es",
            "Tu amigo Alex enseña francés a tu amigo Sam",
            "Tu amigo Sam enseña francés a tu amigo Alex",
            "francés",
            ". ¿Es correcto?",
            "Sí",
        ),
        (
            "pt",
            "Seu amigo Alex ensina francês ao seu amigo Sam",
            "Seu amigo Sam ensina francês ao seu amigo Alex",
            "francês",
            ". Entendi direito?",
            "Sim",
        ),
        (
            "es",
            "Tu hermano mayor enseña francés a tu hermano menor",
            "Tu hermano menor enseña francés a tu hermano mayor",
            "francés",
            ". ¿Es correcto?",
            "Sí",
        ),
        (
            "pt",
            "Seu irmão mais velho ensina francês ao seu irmão mais novo",
            "Seu irmão mais novo ensina francês ao seu irmão mais velho",
            "francês",
            ". Entendi direito?",
            "Sim",
        ),
    ]
    for idx, (lang, claim, swapped_claim, topic, ending, yes_word) in enumerate(
        role_cases
    ):
        for swapped in (False, True):
            r_dir = tmp_path / f"r16-role-{idx}-{swapped}"
            r_dir.mkdir()
            data_r = DataSovereignty(r_dir)
            sid_r = data_r.store.create_session()
            node_id: int | None = None
            for origin in ("one", "one", "two"):
                node_id = data_r.model.upsert_node("pattern", claim, session_id=origin)
            assert node_id is not None
            target_node_id = node_id
            assert data_r.model.propose(target_node_id)
            svc_ins = InsightService(data_r.model)
            ctx_r = ContextAssembler(
                data_r.model,
                data_r.store,
                embedder=SemanticTestEmbedder(),
                insight_service=svc_ins,
            )
            reflection = (swapped_claim if swapped else claim) + ending

            class _RoleResponder:
                def __init__(self, expected_topic: str, refl: str) -> None:
                    self._topic = expected_topic
                    self._refl = refl

                async def respond(
                    self, text: str, context: TurnContext, **_kw: object
                ) -> str:
                    if text == self._topic:
                        assert context["insight"]
                        return self._refl
                    return "OK."

            svc_r = TextTurnService(
                store=data_r.store,
                model=data_r.model,
                context=ctx_r,
                responder=_RoleResponder(topic, reflection),
            )

            async def _run_role(
                service: TextTurnService = svc_r,
                t: str = topic,
                lg: str = lang,
                sid: str = sid_r,
                yw: str = yes_word,
                nid: int = target_node_id,
                expected_refl: str = reflection,
                insight_svc: InsightService = svc_ins,
                sovereignty: DataSovereignty = data_r,
            ) -> tuple[str, str]:
                first = await service.turn(t, lg, session_id=sid)
                assert first.reply == expected_refl
                state = str(insight_svc.list()[0]["state"])
                await service.turn(yw, lg, session_id=sid)
                node_after = sovereignty.model.get_node(nid)
                assert node_after is not None
                return state, str(node_after["status"])

            actual = asyncio.run(_run_role())
            expected = ("queued", "proposed") if swapped else ("shown", "proposed")
            assert actual == expected, (idx, lang, swapped, actual)

    # 7. Background cancellation cleanup retries past transient SQLite lock contention.
    d7 = tmp_path / "r16-cleanup-retry"
    d7.mkdir()
    data7 = DataSovereignty(d7)
    sid7 = data7.store.create_session()
    hold_entered = Event()
    proceed = Event()
    release_calls = 0
    release_done = Event()
    orig_release = data7.store.release_reconnect_answer
    orig_hold = data7.store.hold_responder_handoff

    def _flaky_release(*args: object, **kwargs: object) -> tuple[int, str] | None:
        nonlocal release_calls
        release_calls += 1
        if release_calls == 1:
            raise sqlite3.OperationalError("database is locked")
        try:
            return orig_release(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            release_done.set()

    def _signal_hold(s: str, g: str) -> object:
        hold_entered.set()
        assert proceed.wait(5.0)
        return orig_hold(s, g)

    class _Ctx7:
        def assemble(self, *_a: object, **_kw: object) -> TurnContext:
            return _empty_turn_context()

    dispatches7: list[int] = []

    class _Reply7:
        async def respond(self, *_a: object, **_kw: object) -> str:
            dispatches7.append(1)
            return "Okay."

    svc7 = TextTurnService(
        store=data7.store,
        model=data7.model,
        context=_Ctx7(),  # type: ignore[arg-type]
        responder=_Reply7(),
    )
    with monkeypatch.context() as mp:
        mp.setattr(data7.store, "release_reconnect_answer", _flaky_release)
        mp.setattr(data7.store, "hold_responder_handoff", _signal_hold)

        async def _run_cancel_retry() -> None:
            task = asyncio.create_task(svc7.turn("Hello", "en", session_id=sid7))
            try:
                assert await asyncio.to_thread(hold_entered.wait, 5.0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                proceed.set()
            assert await asyncio.to_thread(release_done.wait, 5.0)

        asyncio.run(_run_cancel_retry())
    assert dispatches7 == []
    assert release_calls >= 2
    with sqlite3.connect(data7.db_path) as conn:
        row7 = conn.execute(
            "SELECT id, reconnect_attempt_count, reconnect_attempt_token FROM turns WHERE role = 'user' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row7 is not None
    assert (row7[1], row7[2]) == (0, None)
    assert data7.store.admit_reconnect_answer(sid7, int(row7[0]), "retry-ok", hold_seconds=1.0) is True

    # 8. 10,001 matching document rows round-trip through approval_token without hitting 422.
    with monkeypatch.context() as mp:
        root8 = tmp_path / "r16-cardinality"
        data8, kb8, client8 = _make_owner(root8, mp)
        kb8.ingest_bytes(b"Cobalt worksheet", "worksheet.txt", "text/plain")
        with sqlite3.connect(data8.db_path) as db8:
            db8.execute(
                """
                WITH RECURSIVE n(i) AS (VALUES(2) UNION ALL SELECT i+1 FROM n WHERE i < 10001)
                INSERT INTO research_documents
                  (source_title, source_ref, filename, media_type, format, content_hash,
                   original_size, extracted_markdown, status, ingested_at, updated_at)
                SELECT 'Cobalt worksheet', 'worksheet-'||i, 'worksheet-'||i||'.txt',
                       'text/plain', 'text', printf('%064x', i), 14,
                       'Cobalt worksheet', 'indexed', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                FROM n
                """
            )
        rule8 = {"kind": "never_store", "value": "cobalt"}
        prev8 = client8.post("/api/graph/boundaries/preview", json=rule8).json()[
            "preview"
        ]
        assert prev8["research_documents"] == 10001
        token8 = cast(str, prev8["approval_token"])
        assert len(token8) == 64
        saved8 = client8.post(
            "/api/graph/boundaries",
            json={
                **rule8,
                "expected_total": prev8["total"],
                "expected_research_documents": prev8["research_documents"],
                "expected_approval_token": token8,
            },
        )
        assert saved8.status_code == 200, saved8.text
        with sqlite3.connect(data8.db_path) as db8:
            remaining8 = int(
                db8.execute("SELECT COUNT(*) FROM research_documents").fetchone()[0]
            )
        assert remaining8 == 0


def test_r17_restore_v3_html_form_hidden_roles_edited_token_and_admission_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regressions for all R17 P1 and P2 findings."""
    import asyncio
    import base64
    import json
    import sqlite3
    from threading import Event
    from typing import cast

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_context import SemanticTestEmbedder
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import (
        TextTurnService,
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    def _make_owner(
        root: Path, mp: pytest.MonkeyPatch
    ) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def _has_bytes(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        exp = cast(dict[str, object], client.get("/api/data/export").json())
        files = cast(list[dict[str, object]], exp["files"])
        in_export = any(
            base64.b64decode(str(f["content_base64"])) == raw for f in files
        )
        docs = cast(
            list[dict[str, object]],
            ResearchKB(root, embedder=SemanticEmbedder()).export_all()["documents"],
        )
        in_lib = any(
            base64.b64decode(str(d["artifact_base64"])) == raw for d in docs
        )
        return in_export, in_lib

    def _apply_with_token(client: HttpTestClient, term: str) -> tuple[int, int]:
        rule = {"kind": "never_store", "value": term}
        prev = cast(
            dict[str, object],
            client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
        )
        resp = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": prev["total"],
                "expected_research_documents": prev["research_documents"],
                "expected_approval_token": prev["approval_token"],
            },
        )
        assert resp.status_code == 200, resp.text
        removed = cast(dict[str, int], resp.json()["removed"])
        return (
            cast(int, prev["research_documents"]),
            int(removed["research_documents_removed"]),
        )

    # 1. P1 #1: Restoring a backup with a stale v3 HTML cache ("Carpet" for Car/pet)
    #    under an active "carpet" rule preserves the file; "pet" drops it.
    for term, keep in (("carpet", True), ("pet", False)):
        with monkeypatch.context() as mp:
            src_root = tmp_path / f"r17-v3-src-{term}"
            src_root.mkdir()
            src_data = DataSovereignty(src_root)
            src_kb = ResearchKB(src_root, embedder=SemanticEmbedder())
            raw_v3 = (
                b"<html><body><details open><summary>Car</summary>pet</details></body></html>"
            )
            doc_id = int(
                src_kb.ingest_bytes(raw_v3, "notes.html", "text/html")["document_id"]
            )
            detail = src_kb.document(doc_id)
            assert detail is not None
            for blk in cast(list[dict[str, object]], detail["blocks"]):
                assert src_kb.correct_block(doc_id, str(blk["anchor"]), "Corrected.")
            snap = src_data.export_snapshot()
            snap["research_original_texts"] = {str(doc_id): "Carpet"}
            snap["research_original_texts_version"] = 3
            snap["research_original_text_versions"] = {str(doc_id): 3}

            dst_root = tmp_path / f"r17-v3-dst-{term}"
            _dst_data, _dst_kb, client = _make_owner(dst_root, mp)
            assert _apply_with_token(client, term) == (0, 0)
            restored = client.post(
                "/api/data/restore",
                files={
                    "file": (
                        "backup.json",
                        json.dumps(snap).encode("utf-8"),
                        "application/json",
                    )
                },
            )
            assert restored.status_code == 200, restored.text
            assert _has_bytes(client, dst_root, raw_v3) == (keep, keep)

    # 2 & 3. Erasure reads all HTML source text: form inputs, hidden inputs, template and noscript match.
    #        Single-region HTML uploads (<form>/<header>/<footer>/<nav>) succeed with 200.
    for tag, want in (
        ("input-text", 1),
        ("input-submit", 1),
        ("textarea", 1),
        ("input-hidden", 1),
        ("template", 1),
        ("noscript", 1),
        ("nav", 1),
    ):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r17-html-{tag}"
            _data, kb, client = _make_owner(root, mp)
            markup = (
                f'<form><input type="{tag[6:]}" value="Cobalt"></form>'
                if tag.startswith("input-")
                else f"<{tag}><p>Cobalt</p></{tag}>"
            )
            raw = (
                f"<html><body><main>Garden checklist.</main>{markup}</body></html>"
            ).encode()
            kb.ingest_bytes(raw, "worksheet.html", "text/html")
            assert _apply_with_token(client, "cobalt") == (want, want)
            assert _has_bytes(client, root, raw) == (not want, not want)

    for single_tag in ("form", "header", "footer", "nav"):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r17-single-{single_tag}"
            _data, _kb, client = _make_owner(root, mp)
            raw = (
                f"<html><body><{single_tag}><p>Garden checklist.</p></{single_tag}></body></html>"
            ).encode()
            up = client.post(
                "/api/research/ingest",
                files={"file": ("worksheet.html", raw, "text/html")},
            )
            assert up.status_code == 200, (single_tag, up.text)

    # 4. P1 #4: Exact name matching (Luca vs Lucas) and plain-name subject swaps in EN/ES/PT.
    role_cases = [
        ("en", "Your friend Luca teaches your friend Lucas French", "Your friend Lucas teaches your friend Luca French", "French", ". Is that right?", "Yes"),
        ("es", "Tu amigo Luca enseña francés a tu amigo Lucas", "Tu amigo Lucas enseña francés a tu amigo Luca", "francés", ". ¿Es correcto?", "Sí"),
        ("pt", "Seu amigo Luca ensina francês ao seu amigo Lucas", "Seu amigo Lucas ensina francês ao seu amigo Luca", "francês", ". Entendi direito?", "Sim"),
        ("en", "Alex teaches Sam French", "Sam teaches Alex French", "French", ". Is that right?", "Yes"),
        ("es", "Alex enseña francés a Sam", "Sam enseña francés a Alex", "francés", ". ¿Es correcto?", "Sí"),
        ("pt", "Alex ensina francês ao Sam", "Sam ensina francês ao Alex", "francês", ". Entendi direito?", "Sim"),
    ]
    for idx, (lang, claim, reverse, topic, ending, yes_word) in enumerate(role_cases):
        for swapped in (False, True):
            r_dir = tmp_path / f"r17-role-{idx}-{swapped}"
            r_dir.mkdir()
            data_r = DataSovereignty(r_dir)
            sid_r = data_r.store.create_session()
            node_id: int | None = None
            for origin in ("one", "one", "two"):
                node_id = data_r.model.upsert_node("pattern", claim, session_id=origin)
            assert node_id is not None
            target_id = node_id
            assert data_r.model.propose(target_id)
            svc_ins = InsightService(data_r.model)
            ctx_r = ContextAssembler(
                data_r.model,
                data_r.store,
                embedder=SemanticTestEmbedder(),
                insight_service=svc_ins,
            )
            reflection = (reverse if swapped else claim) + ending

            class _RoleResponder:
                def __init__(self, expected_topic: str, refl: str) -> None:
                    self._topic = expected_topic
                    self._refl = refl

                async def respond(
                    self, text: str, context: TurnContext, **_kw: object
                ) -> str:
                    if text == self._topic:
                        assert context["insight"]
                        return self._refl
                    return "OK."

            svc_r = TextTurnService(
                store=data_r.store,
                model=data_r.model,
                context=ctx_r,
                responder=_RoleResponder(topic, reflection),
            )

            async def _run_role(
                service: TextTurnService = svc_r,
                t: str = topic,
                lg: str = lang,
                sid: str = sid_r,
                yw: str = yes_word,
                nid: int = target_id,
                expected_refl: str = reflection,
                insight_svc: InsightService = svc_ins,
                sovereignty: DataSovereignty = data_r,
            ) -> tuple[str, str]:
                first = await service.turn(t, lg, session_id=sid)
                assert first.reply == expected_refl
                state = str(insight_svc.list()[0]["state"])
                await service.turn(yw, lg, session_id=sid)
                node_after = sovereignty.model.get_node(nid)
                assert node_after is not None
                return state, str(node_after["status"])

            actual = asyncio.run(_run_role())
            expected = ("queued", "proposed") if swapped else ("shown", "proposed")
            assert actual == expected, (idx, lang, swapped, actual)

    # 5, 6, 8, 9. R15 totals-only claim deletion rejected; edited statement invalidates
    #             approval_token; release-base 409 detail is a readable string; preview
    #             includes uploaded filename in sample_statements.
    with monkeypatch.context() as mp:
        root_s = tmp_path / "r17-scope"
        data_s, kb_s, client_s = _make_owner(root_s, mp)
        kb_s.ingest_bytes(b"Cobalt notes", "notes.txt", "text/plain")
        rule_s = {"kind": "never_store", "value": "cobalt"}
        prev_doc = cast(
            dict[str, object],
            client_s.post("/api/graph/boundaries/preview", json=rule_s).json()["preview"],
        )
        assert "notes.txt" in cast(list[str], prev_doc["sample_statements"])
        legacy_resp = client_s.post("/api/graph/boundaries", json=rule_s)
        assert legacy_resp.status_code == 409
        assert isinstance(legacy_resp.json()["detail"], str)
        assert "refresh" in legacy_resp.json()["detail"].lower()

        assert kb_s.delete_document(1)
        nid_s = data_s.model.add_user_statement("goal", "I collect cobalt pigments")
        assert nid_s is not None
        r15_resp = client_s.post(
            "/api/graph/boundaries", json={**rule_s, "expected_total": 1}
        )
        assert r15_resp.status_code == 409
        assert data_s.model.get_node(nid_s) is not None

        prev_claim = cast(
            dict[str, object],
            client_s.post("/api/graph/boundaries/preview", json=rule_s).json()["preview"],
        )
        patch_resp = client_s.patch(
            f"/api/graph/nodes/{nid_s}",
            json={"statement": "My child has a cobalt allergy"},
        )
        assert patch_resp.status_code == 200
        stale_edit = client_s.post(
            "/api/graph/boundaries",
            json={
                **rule_s,
                "expected_total": prev_claim["total"],
                "expected_research_documents": prev_claim["research_documents"],
                "expected_approval_token": prev_claim["approval_token"],
            },
        )
        assert stale_edit.status_code == 409
        assert data_s.model.get_node(nid_s) is not None

    # 7. P2 #7: Cancellation during admission retries cleanup past transient SQLite lock.
    d_adm = tmp_path / "r17-admit-cancel-retry"
    d_adm.mkdir()
    data_a = DataSovereignty(d_adm)
    sid_a = data_a.store.create_session()
    committed_a, deliver_a, released_a = Event(), Event(), Event()
    admit_ids: list[int] = []
    rel_calls = 0
    resp_calls: list[int] = []
    orig_admit_a = data_a.store.admit_reconnect_answer
    orig_rel_a = data_a.store.release_reconnect_answer

    def _hold_admit(s: str, i: int, tok: str, **kw: object) -> bool:
        ok = orig_admit_a(s, i, tok, **kw)  # type: ignore[arg-type]
        if ok and not admit_ids:
            admit_ids.append(i)
            committed_a.set()
            assert deliver_a.wait(5.0)
        return ok

    def _flaky_admit_rel(*args: object, **kwargs: object) -> tuple[int, str] | None:
        nonlocal rel_calls
        rel_calls += 1
        if rel_calls == 1:
            raise sqlite3.OperationalError("database is locked")
        try:
            return orig_rel_a(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            released_a.set()

    class _CtxA:
        def assemble(self, *_a: object, **_kw: object) -> TurnContext:
            return _empty_turn_context()

    class _ReplyA:
        async def respond(self, *_a: object, **_kw: object) -> str:
            resp_calls.append(1)
            return "Okay."

    svc_a = TextTurnService(
        store=data_a.store,
        model=data_a.model,
        context=_CtxA(),  # type: ignore[arg-type]
        responder=_ReplyA(),
    )
    with monkeypatch.context() as mp:
        mp.setattr(data_a.store, "admit_reconnect_answer", _hold_admit)
        mp.setattr(data_a.store, "release_reconnect_answer", _flaky_admit_rel)

        async def _run_admit_cancel() -> None:
            task = asyncio.create_task(
                svc_a.turn("Hello", "en", session_id=sid_a, submission_id="r17-adm-1")
            )
            assert await asyncio.to_thread(committed_a.wait, 5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            deliver_a.set()
            assert await asyncio.to_thread(released_a.wait, 5.0)
            await asyncio.sleep(0.05)
            assert resp_calls == []
            assert rel_calls >= 2
            res = await svc_a.turn(
                "Hello", "en", session_id=sid_a, submission_id="r17-adm-1"
            )
            assert res.reply == "Okay."

        asyncio.run(_run_admit_cancel())


def test_r18_backup_roundtrip_placeholders_multiword_names_v5_ocr_shutdown_and_titled_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regressions for all R18 P1/P2 findings and historical mutation guards."""
    import asyncio
    import base64
    import io
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from typing import cast

    from fastapi.testclient import TestClient
    from PIL import Image, ImageDraw

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_context import SemanticTestEmbedder
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import (
        TextTurnService,
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    def _make_owner(
        root: Path, mp: pytest.MonkeyPatch
    ) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def _has_bytes(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        exp = cast(dict[str, object], client.get("/api/data/export").json())
        files = cast(list[dict[str, object]], exp["files"])
        in_export = any(
            base64.b64decode(str(f["content_base64"])) == raw for f in files
        )
        docs = cast(
            list[dict[str, object]],
            ResearchKB(root, embedder=SemanticEmbedder()).export_all()["documents"],
        )
        in_lib = any(
            base64.b64decode(str(d["artifact_base64"])) == raw for d in docs
        )
        return in_export, in_lib

    def _apply_with_token(client: HttpTestClient, term: str) -> tuple[int, int]:
        rule = {"kind": "never_store", "value": term}
        prev = cast(
            dict[str, object],
            client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
        )
        resp = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": prev["total"],
                "expected_research_documents": prev["research_documents"],
                "expected_approval_token": prev["approval_token"],
            },
        )
        assert resp.status_code == 200, resp.text
        removed = cast(dict[str, int], resp.json()["removed"])
        return (
            cast(int, prev["research_documents"]),
            int(removed["research_documents_removed"]),
        )

    # 1. P1 #1 + historical live/restore mutation guards:
    #    A stale v5 generated block ("Cobalt") absent from the original is ignored on live preview,
    #    on same-owner export -> restore round trip, and on restore of a stale backup,
    #    while an owner_edit "Cobalt" block IS matched and filtered.
    for owner_edit in (False, True):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r18-roundtrip-{owner_edit}"
            data, kb, client = _make_owner(root, mp)
            raw_tpl = (
                b"<main>Garden checklist.</main><template><p>Sorrel</p></template>"
            )
            doc_id = int(
                kb.ingest_bytes(raw_tpl, "notes.html", "text/html")["document_id"]
            )
            # Simulate a historical v5 generated block alongside v5 cache.
            with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                with conn:
                    conn.execute(
                        """
                        INSERT INTO research_blocks
                          (doc_id, anchor, heading, text, extraction_method, confidence, needs_review)
                        VALUES (?, 'section-tpl-block-2', NULL, 'Cobalt', ?, 1.0, 0)
                        """,
                        (doc_id, "owner_edit" if owner_edit else "digital"),
                    )
                    conn.execute(
                        "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                        (doc_id,),
                    )
                    conn.execute(
                        "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                        (doc_id,),
                    )
            counts = _apply_with_token(client, "cobalt")
            if owner_edit:
                assert counts == (1, 1)
                assert _has_bytes(client, root, raw_tpl) == (False, False)
            else:
                assert counts == (0, 0)
                assert _has_bytes(client, root, raw_tpl) == (True, True)
                downloaded = client.get("/api/data/export").json()
                restored = client.post(
                    "/api/data/restore",
                    files={
                        "file": (
                            "backup.json",
                            json.dumps(downloaded).encode("utf-8"),
                            "application/json",
                        )
                    },
                )
                assert restored.status_code == 200, restored.text
                assert _has_bytes(client, root, raw_tpl) == (True, True)
                assert _apply_with_token(client, "cobalt") == (0, 0)

    # 2. Placeholders and values are source text: they match whether or not a control is filled.
    form_cases = (
        ("empty-text", "<input placeholder='Cobalt'>", 1),
        ("filled-text", "<input value='Garden' placeholder='Cobalt'>", 1),
        ("empty-textarea", "<textarea placeholder='Cobalt'></textarea>", 1),
        ("filled-textarea", "<textarea placeholder='Cobalt'>Garden</textarea>", 1),
        ("empty-password", "<input type='password' placeholder='Cobalt'>", 1),
        ("filled-password", "<input type='password' value='Cobalt'>", 1),
    )
    for cname, markup, want in form_cases:
        with monkeypatch.context() as mp:
            root = tmp_path / f"r18-form-{cname}"
            _data, kb, client = _make_owner(root, mp)
            raw = f"<main>Garden checklist</main><form>{markup}</form>".encode()
            kb.ingest_bytes(raw, "notes.html", "text/html")
            assert _apply_with_token(client, "cobalt") == (want, want), cname
            assert _has_bytes(client, root, raw) == (not want, not want), cname

    # 3. P1 #3: Same-first-name full participant names (Alex Rivera vs Alex Silva) in EN/ES/PT.
    name_cases = [
        ("en", "Alex Rivera teaches Alex Silva French", "Alex Silva teaches Alex Rivera French", "French", ". Is that right?", "Yes", "It sounds like "),
        ("es", "Alex Rivera enseña francés a Alex Silva", "Alex Silva enseña francés a Alex Rivera", "francés", ". ¿Es correcto?", "Sí", "Parece que "),
        ("pt", "Alex Rivera ensina francês a Alex Silva", "Alex Silva ensina francês a Alex Rivera", "francês", ". Entendi direito?", "Sim", "Parece que "),
    ]
    for idx, (lang, claim, reverse, topic, ending, yes_word, frame) in enumerate(name_cases):
        for framed in (False, True):
            for swapped in (False, True):
                r_dir = tmp_path / f"r18-fullname-{idx}-{framed}-{swapped}"
                r_dir.mkdir()
                data_r = DataSovereignty(r_dir)
                sid_r = data_r.store.create_session()
                nid: int | None = None
                for origin in ("one", "one", "two"):
                    nid = data_r.model.upsert_node("pattern", claim, session_id=origin)
                assert nid is not None
                target_id = nid
                assert data_r.model.propose(target_id)
                svc_ins = InsightService(data_r.model)
                ctx_r = ContextAssembler(
                    data_r.model,
                    data_r.store,
                    embedder=SemanticTestEmbedder(),
                    insight_service=svc_ins,
                )
                reflection = (frame if framed else "") + (reverse if swapped else claim) + ending

                class _FullNameResponder:
                    def __init__(self, expected_topic: str, refl: str) -> None:
                        self._topic = expected_topic
                        self._refl = refl

                    async def respond(
                        self, text: str, context: TurnContext, **_kw: object
                    ) -> str:
                        if text == self._topic:
                            assert context["insight"]
                            return self._refl
                        return "OK."

                svc_r = TextTurnService(
                    store=data_r.store,
                    model=data_r.model,
                    context=ctx_r,
                    responder=_FullNameResponder(topic, reflection),
                )

                async def _run_full(
                    service: TextTurnService = svc_r,
                    t: str = topic,
                    lg: str = lang,
                    sid: str = sid_r,
                    yw: str = yes_word,
                    node_pk: int = target_id,
                    expected_refl: str = reflection,
                    ins: InsightService = svc_ins,
                    sov: DataSovereignty = data_r,
                ) -> tuple[str, str]:
                    first = await service.turn(t, lg, session_id=sid)
                    assert first.reply == expected_refl
                    st = str(ins.list()[0]["state"])
                    await service.turn(yw, lg, session_id=sid)
                    node_after = sov.model.get_node(node_pk)
                    assert node_after is not None
                    return st, str(node_after["status"])

                actual = asyncio.run(_run_full())
                expected = ("queued", "proposed") if swapped else ("shown", "proposed")
                assert actual == expected, (lang, framed, swapped, actual)

    # 4. P2 #4: Offline v5 PNG OCR cache stays readable without 503; v1 incomplete still returns 503.
    img = Image.new("RGB", (300, 100), "white")
    ImageDraw.Draw(img).text((20, 40), "Cobalt", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_raw = buf.getvalue()
    for ver, expect_status in ((5, 200), (1, 503)):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r18-ocr-v{ver}"
            data, kb, client = _make_owner(root, mp)
            doc_id = int(kb.ingest_bytes(png_raw, "scan.png", "image/png")["document_id"])
            detail = kb.document(doc_id)
            assert detail is not None
            for blk in cast(list[dict[str, object]], detail["blocks"]):
                assert kb.correct_block(doc_id, str(blk["anchor"]), "Reviewed garden worksheet.")
            with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                with conn:
                    conn.execute(
                        "UPDATE research_original_text SET text = 'Cobalt', extractor_version = ? WHERE doc_id = ?",
                        (ver, doc_id),
                    )
            empty_tess = tmp_path / f"r18-empty-tess-{ver}"
            empty_tess.mkdir()
            mp.setenv("TESSDATA_PREFIX", str(empty_tess))
            prev_resp = client.post(
                "/api/graph/boundaries/preview",
                json={"kind": "never_store", "value": "cobalt"},
            )
            assert prev_resp.status_code == expect_status, (ver, prev_resp.text)

    # 5. P2 #5: Cancelled committed admission during draining executor shutdown still releases lease.
    d_sh = tmp_path / "r18-shutdown-draining"
    d_sh.mkdir()
    data_sh = DataSovereignty(d_sh)
    sid_sh = data_sh.store.create_session()
    admitted_sh, return_sh, shutdown_sh, released_sh = Event(), Event(), Event(), Event()
    resp_sh: list[int] = []
    real_admit_sh = data_sh.store.admit_reconnect_answer
    real_rel_sh = data_sh.store.release_reconnect_answer

    def _held_sh(*args: object, **kwargs: object) -> bool:
        ok = real_admit_sh(*args, **kwargs)  # type: ignore[arg-type]
        if ok and not admitted_sh.is_set():
            admitted_sh.set()
            assert return_sh.wait(8.0)
        return ok

    def _rel_sh(*args: object, **kwargs: object) -> tuple[int, str] | None:
        try:
            return real_rel_sh(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            released_sh.set()

    class _CtxSh:
        def assemble(self, *_a: object, **_kw: object) -> TurnContext:
            return _empty_turn_context()

    class _ReplySh:
        async def respond(self, *_a: object, **_kw: object) -> str:
            resp_sh.append(1)
            return "Okay."

    class _ObservedExec(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_sh.set()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def _drain_job() -> None:
        assert shutdown_sh.wait(8.0)
        return_sh.set()
        time.sleep(0.3)

    with monkeypatch.context() as mp:
        mp.setattr(data_sh.store, "admit_reconnect_answer", _held_sh)
        mp.setattr(data_sh.store, "release_reconnect_answer", _rel_sh)

        async def _first_sh() -> None:
            loop = asyncio.get_running_loop()
            loop.set_default_executor(_ObservedExec(max_workers=3))
            loop.run_in_executor(None, _drain_job)
            svc_sh = TextTurnService(
                store=data_sh.store,
                model=data_sh.model,
                context=_CtxSh(),  # type: ignore[arg-type]
                responder=_ReplySh(),
            )
            task = asyncio.create_task(
                svc_sh.turn("Hello", "en", session_id=sid_sh, submission_id="r18-sh")
            )
            assert await asyncio.to_thread(admitted_sh.wait, 5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_first_sh())
        assert released_sh.is_set()
        assert resp_sh == []
        svc_retry = TextTurnService(
            store=data_sh.store,
            model=data_sh.model,
            context=_CtxSh(),  # type: ignore[arg-type]
            responder=_ReplySh(),
        )
        retry_res = asyncio.run(
            asyncio.wait_for(
                svc_retry.turn("Hello", "en", session_id=sid_sh, submission_id="r18-sh"),
                3.0,
            )
        )
        assert retry_res.reply == "Okay."

    # 7. P2 #7: 3 matching claims + 1 upload reserves a visible slot in samples[:3] for filename.
    with monkeypatch.context() as mp:
        root_m = tmp_path / "r18-mixed-samples"
        data_m, kb_m, client_m = _make_owner(root_m, mp)
        for text_m in ("Study cobalt", "Paint with cobalt", "Read about cobalt"):
            data_m.model.add_user_statement("goal", text_m)
        kb_m.ingest_bytes(b"Cobalt worksheet.", "notes.txt", "text/plain")
        prev_m = cast(
            dict[str, object],
            client_m.post(
                "/api/graph/boundaries/preview",
                json={"kind": "never_store", "value": "cobalt"},
            ).json()["preview"],
        )
        samples_m = cast(list[str], prev_m["sample_statements"])
        assert "notes.txt" in samples_m[:3], samples_m

    # 8. P2 #8: Titled HTML with body inside form/header/footer/nav indexes its body paragraph.
    for tag in ("form", "header", "footer", "nav"):
        with monkeypatch.context() as mp:
            root_t = tmp_path / f"r18-titled-{tag}"
            _data_t, _kb_t, client_t = _make_owner(root_t, mp)
            body_text = "My garden worksheet describes cobalt pigments."
            raw_t = (
                f"<html><head><title>Worksheet</title></head><body><{tag}><p>{body_text}</p></{tag}></body></html>"
            ).encode()
            up_t = client_t.post(
                "/api/research/ingest",
                files={"file": ("notes.html", raw_t, "text/html")},
            )
            assert up_t.status_code == 200, (tag, up_t.text)
            did_t = int(cast(dict[str, object], up_t.json()["ingest"])["document_id"])  # type: ignore[arg-type]
            doc_t = cast(
                dict[str, object],
                client_t.get(f"/api/research/{did_t}").json()["document"],
            )
            blks_t = [str(b["text"]) for b in cast(list[dict[str, object]], doc_t["blocks"])]
            assert any(body_text in b for b in blks_t), (tag, blks_t)


def test_r19_inherited_heading_html_visibility_refresh_multipart_names_shutdown_and_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regressions for all R19 P1/P2 findings and the four surviving mutations."""
    import asyncio
    import base64
    import io
    import json
    import sqlite3
    import threading
    import time
    from contextlib import contextmanager
    from typing import cast

    from fastapi.testclient import TestClient
    from PIL import Image, ImageDraw

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_context import SemanticTestEmbedder
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import (
        TextTurnService,
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    def _make_owner(
        root: Path, mp: pytest.MonkeyPatch
    ) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def _has_bytes(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        exp = cast(dict[str, object], client.get("/api/data/export").json())
        files = cast(list[dict[str, object]], exp["files"])
        in_export = any(
            base64.b64decode(str(f["content_base64"])) == raw for f in files
        )
        docs = cast(
            list[dict[str, object]],
            ResearchKB(root, embedder=SemanticEmbedder()).export_all()["documents"],
        )
        in_lib = any(
            base64.b64decode(str(d["artifact_base64"])) == raw for d in docs
        )
        return in_export, in_lib

    def _apply_with_token(client: HttpTestClient, term: str) -> tuple[int, int]:
        rule = {"kind": "never_store", "value": term}
        prev = cast(
            dict[str, object],
            client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
        )
        resp = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": prev["total"],
                "expected_research_documents": prev["research_documents"],
                "expected_approval_token": prev["approval_token"],
            },
        )
        assert resp.status_code == 200, resp.text
        removed = cast(dict[str, int], resp.json()["removed"])
        return (
            cast(int, prev["research_documents"]),
            int(removed["research_documents_removed"]),
        )

    # 1. P1 #1: Owner correction on a paragraph with an inherited stale heading absent
    #    from the original does NOT delete the original on live or restore.
    for case_h in ("hidden-title", "visible-title", "corrected-to-term"):
        with monkeypatch.context() as mp:
            root = tmp_path / f"r19-heading-{case_h}"
            data, kb, client = _make_owner(root, mp)
            head_tag = (
                "<h2>Cobalt</h2>"
                if case_h == "visible-title"
                else "<template><h2>Sorrel</h2></template>"
            )
            raw_h = f"{head_tag}<p>Garden worksheet.</p>".encode()
            did = int(kb.ingest_bytes(raw_h, "notes.html", "text/html")["document_id"])
            edited_text = (
                "Reviewed cobalt worksheet."
                if case_h == "corrected-to-term"
                else "Reviewed garden worksheet."
            )
            # Simulate R17 edited block inheriting heading='Cobalt' with v5 cache.
            with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                with conn:
                    conn.execute(
                        """
                        UPDATE research_blocks
                        SET heading = 'Cobalt', text = ?, extraction_method = 'owner_edit',
                            edited_at = '2026-12-13T00:00:00Z'
                        WHERE doc_id = ?
                        """,
                        (edited_text, did),
                    )
                    conn.execute(
                        "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                        (did,),
                    )
                    conn.execute(
                        "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                        (did,),
                    )
            want_delete = case_h != "hidden-title"
            # Capture a pre-rule backup, then re-stamp stale R17 state in both
            # the snapshot JSON (restore path) and live SQLite (live erasure path)
            # because export_snapshot() refreshes stale HTML blocks in place.
            pre_snap = data.export_snapshot()
            snap_tables = cast(dict[str, list[dict[str, object]]], pre_snap["tables"])
            for blk_row in snap_tables.get("research_blocks", []):
                if blk_row.get("doc_id") == did:
                    blk_row["heading"] = "Cobalt"
                    blk_row["text"] = edited_text
                    blk_row["extraction_method"] = "owner_edit"
                    blk_row["edited_at"] = "2026-12-13T00:00:00Z"
            for doc_row in snap_tables["research_documents"]:
                doc_row.pop("blocks_extractor_version", None)
            pre_snap["research_original_texts_version"] = 5
            pre_snap["research_original_text_versions"] = {str(did): 5}
            with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                with conn:
                    conn.execute(
                        """
                        UPDATE research_blocks
                        SET heading = 'Cobalt', text = ?, extraction_method = 'owner_edit',
                            edited_at = '2026-12-13T00:00:00Z'
                        WHERE doc_id = ?
                        """,
                        (edited_text, did),
                    )
                    conn.execute(
                        "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                        (did,),
                    )
                    conn.execute(
                        "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                        (did,),
                    )
            assert _apply_with_token(client, "cobalt") == (
                int(want_delete),
                int(want_delete),
            ), case_h
            assert _has_bytes(client, root, raw_h) == (
                not want_delete,
                not want_delete,
            ), case_h
            # Restore the R17 snapshot under the active rule into a fresh destination.
            dst_h = tmp_path / f"r19-heading-restore-{case_h}"
            _d_h, _kb_h, client_h = _make_owner(dst_h, mp)
            assert _apply_with_token(client_h, "cobalt") == (0, 0)
            res_h = client_h.post(
                "/api/data/restore",
                files={
                    "file": (
                        "backup.json",
                        json.dumps(pre_snap).encode("utf-8"),
                        "application/json",
                    )
                },
            )
            assert res_h.status_code == 200, (case_h, res_h.text)
            assert _has_bytes(client_h, dst_h, raw_h) == (
                not want_delete,
                not want_delete,
            ), (case_h, "restore")

    # 2. Control values, placeholders and hidden, closed or unlisted elements are all source
    #    text, so each one matches regardless of how a browser would show it.
    form_checks = (
        ("textarea-space", '<textarea placeholder="Cobalt"> </textarea>', True),
        ("textarea-initial-newline", '<textarea placeholder="Cobalt">\n</textarea>', True),
        ("textarea-initial-cr", '<textarea placeholder="Cobalt">\r</textarea>', True),
        ("number-invalid", '<input type="number" value="Garden" placeholder="Cobalt">', True),
        ("number-plus", '<input type="number" value="+5" placeholder="Cobalt">', True),
        ("number-invalid-source", '<input type="number" value="Cobalt" placeholder="Garden">', True),
        ("date-invalid", '<input type="date" value="Cobalt" placeholder="Garden">', True),
        ("hidden-paragraph", "<p hidden>Cobalt</p>", True),
        ("hidden-nested", "<div hidden><div>A</div><p>Cobalt</p></div>", True),
        ("visible-paragraph", "<p>Cobalt</p>", True),
        ("email-whitespace", '<input type="email" value=" " placeholder="Cobalt">', True),
        ("url-whitespace", '<input type="url" value="   " placeholder="Cobalt">', True),
        ("text-newline", '<input type="text" value="&#10;" placeholder="Cobalt">', True),
        ("dialog-closed", "<dialog><p>Cobalt</p></dialog>", True),
        ("dialog-open", "<dialog open><p>Cobalt</p></dialog>", True),
        ("datalist", "<datalist><option>Cobalt</option></datalist>", True),
    )
    for cname, el_html, should_match in form_checks:
        with monkeypatch.context() as mp:
            root = tmp_path / f"r19-vis-{cname}"
            _data, _kb, client = _make_owner(root, mp)
            raw = f"<main>Garden worksheet</main><form>{el_html}</form>".encode()
            up = client.post(
                "/api/research/ingest",
                files={"file": ("notes.html", raw, "text/html")},
            )
            assert up.status_code == 200, (cname, up.text)
            assert _apply_with_token(client, "cobalt") == (
                int(should_match),
                int(should_match),
            ), cname
            assert _has_bytes(client, root, raw) == (
                not should_match,
                not should_match,
            ), cname

    # 3. P1 #3 + generated-library mutation guard:
    #    (a) Fresh HTML upload never indexes <template>/<noscript> blocks;
    #    (b) Stale v5 HTML doc drops a generated block absent from its original from preview and search.
    with monkeypatch.context() as mp:
        root_f = tmp_path / "r19-fresh-lib"
        _data_f, kb_f, _client_f = _make_owner(root_f, mp)
        raw_f = b"<main>Garden worksheet.</main><template><p>Cobalt</p></template><noscript><p>Cobalt</p></noscript>"
        did_f = int(kb_f.ingest_bytes(raw_f, "notes.html", "text/html")["document_id"])
        doc_f = kb_f.document(did_f)
        assert doc_f is not None
        assert all(
            "cobalt" not in str(b["text"]).casefold()
            for b in cast(list[dict[str, object]], doc_f["blocks"])
        )

    with monkeypatch.context() as mp:
        root_l = tmp_path / "r19-stale-lib"
        data_l, kb_l, client_l = _make_owner(root_l, mp)
        raw_l = b"<main>Garden worksheet.</main><template><p>Sorrel</p></template>"
        did_l = int(kb_l.ingest_bytes(raw_l, "notes.html", "text/html")["document_id"])
        with data_l.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute(
                    """
                    INSERT INTO research_blocks
                      (doc_id, anchor, heading, text, extraction_method, confidence, needs_review)
                    VALUES (?, 'section-tpl-block-2', NULL, 'Cobalt sleep entry.', 'digital', 1.0, 0)
                    """,
                    (did_l,),
                )
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                    (did_l,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_l,),
                )
        kb_l.reindex(did_l)
        assert _apply_with_token(client_l, "cobalt") == (0, 0)
        detail_l = cast(
            dict[str, object], client_l.get(f"/api/research/{did_l}").json()["document"]
        )
        blocks_l = [
            str(b["text"]) for b in cast(list[dict[str, object]], detail_l["blocks"])
        ]
        query_l = cast(
            dict[str, object],
            client_l.get("/api/research/query", params={"q": "Cobalt sleep entry"}).json(),
        )
        assert all("Cobalt" not in txt for txt in [*blocks_l, str(query_l["answer"])])

    # 3c. Shifted-anchor refresh preserves owner edit on its exact paragraph without
    #     duplicating the old text or clobbering the following visible paragraph.
    with monkeypatch.context() as mp:
        root_sh = tmp_path / "r19-shift-edit"
        data_sh, kb_sh, client_sh = _make_owner(root_sh, mp)
        raw_sh = (
            b"<template><h2>Cobalt</h2><p>Cobalt sleep entry.</p></template>"
            b"<p>Garden worksheet.</p><p>Afternoon plan.</p>"
        )
        did_sh = int(kb_sh.ingest_bytes(raw_sh, "shift.html", "text/html")["document_id"])
        with data_sh.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (did_sh,))
                conn.execute(
                    """
                    INSERT INTO research_blocks
                      (doc_id, anchor, heading, text, extraction_method, confidence, needs_review, edited_at)
                    VALUES
                      (?, 'section-1', 'Cobalt', 'Cobalt sleep entry.', 'digital', 1.0, 0, NULL),
                      (?, 'section-2', 'Cobalt', 'Reviewed garden worksheet.', 'owner_edit', 1.0, 0, '2026-12-13T00:00:00Z'),
                      (?, 'section-3', 'Cobalt', 'Afternoon plan.', 'digital', 1.0, 0, NULL)
                    """,
                    (did_sh, did_sh, did_sh),
                )
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                    (did_sh,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_sh,),
                )
        det_sh = cast(
            dict[str, object], client_sh.get(f"/api/research/{did_sh}").json()["document"]
        )
        sh_blocks = cast(list[dict[str, object]], det_sh["blocks"])
        assert [str(b["text"]) for b in sh_blocks] == [
            "Reviewed garden worksheet.",
            "Afternoon plan.",
        ]
        assert all(b["heading"] is None for b in sh_blocks)

    # 4. P1 #4 + possessive-surname mutation guard:
    #    Ordered multipart names with particles (Alex da Silva / Alex da Costa),
    #    permuted names (Ana Maria / Maria Ana), and possessive full names.
    name_checks = [
        ("en", "It sounds like ", "Alex da Silva teaches Alex da Costa French", "Alex da Costa teaches Alex da Silva French", "French", ". Is that right?", "Yes"),
        ("es", "Parece que ", "Alex da Silva enseña francés a Alex da Costa", "Alex da Costa enseña francés a Alex da Silva", "francés", ". ¿Es correcto?", "Sí"),
        ("pt", "Parece que ", "Alex da Silva ensina francês a Alex da Costa", "Alex da Costa ensina francês a Alex da Silva", "francês", ". Entendi direito?", "Sim"),
        ("en", "It sounds like ", "Ana Maria teaches Maria Ana French", "Maria Ana teaches Ana Maria French", "French", ". Is that right?", "Yes"),
        ("es", "Parece que ", "Ana Maria enseña francés a Maria Ana", "Maria Ana enseña francés a Ana Maria", "francés", ". ¿Es correcto?", "Sí"),
        ("pt", "Parece que ", "Ana Maria ensina francês a Maria Ana", "Maria Ana ensina francês a Ana Maria", "francês", ". Entendi direito?", "Sim"),
        ("en", "", "Your friend Alex Rivera teaches your friend Alex Silva French", "Your friend Alex Silva teaches your friend Alex Rivera French", "French", ". Is that right?", "Yes"),
    ]
    for idx, (lang, frame, claim, reverse, topic, ending, yes_word) in enumerate(name_checks):
        for aligned in (False, True):
            r_dir = tmp_path / f"r19-name-{idx}-{aligned}"
            r_dir.mkdir()
            data_r = DataSovereignty(r_dir)
            sid_r = data_r.store.create_session()
            nid: int | None = None
            for origin in ("one", "one", "two"):
                nid = data_r.model.upsert_node("pattern", claim, session_id=origin)
            assert nid is not None
            target_id = nid
            assert data_r.model.propose(target_id)
            svc_ins = InsightService(data_r.model)
            ctx_r = ContextAssembler(
                data_r.model,
                data_r.store,
                embedder=SemanticTestEmbedder(),
                insight_service=svc_ins,
            )
            reflection = frame + (claim if aligned else reverse) + ending

            class _MultipartResponder:
                def __init__(self, expected_topic: str, refl: str) -> None:
                    self._topic = expected_topic
                    self._refl = refl

                async def respond(
                    self, text: str, context: TurnContext, **_kw: object
                ) -> str:
                    if text == self._topic:
                        assert context["insight"]
                        return self._refl
                    return "OK."

            svc_r = TextTurnService(
                store=data_r.store,
                model=data_r.model,
                context=ctx_r,
                responder=_MultipartResponder(topic, reflection),
            )

            async def _run_mp(
                service: TextTurnService = svc_r,
                t: str = topic,
                lg: str = lang,
                sid: str = sid_r,
                yw: str = yes_word,
                node_pk: int = target_id,
                expected_refl: str = reflection,
                ins: InsightService = svc_ins,
                sov: DataSovereignty = data_r,
            ) -> tuple[str, str]:
                first = await service.turn(t, lg, session_id=sid)
                assert first.reply == expected_refl
                st = str(ins.list()[0]["state"])
                await service.turn(yw, lg, session_id=sid)
                node_after = sov.model.get_node(node_pk)
                assert node_after is not None
                return st, str(node_after["status"])

            actual = asyncio.run(_run_mp())
            expected = ("shown", "proposed") if aligned else ("queued", "proposed")
            assert actual == expected, (idx, lang, aligned, actual)

    # 5. P2 #5 + no-fallback mutation guard:
    #    (a) Cancelling after default executor shutdown uses dedicated-thread fallback;
    #    (b) Transient SQLite OperationalError during loop shutdown still retries in thread.
    for shutdown_case in ("executor-drained", "retry-after-loop-exit"):
        d_s = tmp_path / f"r19-sh-{shutdown_case}"
        d_s.mkdir()
        data_s = DataSovereignty(d_s)
        sid_s = data_s.store.create_session()
        got_hold = threading.Event()
        entered_rel = threading.Event()
        unlocked_s = threading.Event()
        rel_calls = 0
        calls_s: list[str] = []
        orig_hold_s = data_s.store.hold_responder_handoff
        orig_rel_s = data_s.store.release_reconnect_answer
        writer_s = sqlite3.connect(
            data_s.db_path, isolation_level=None, check_same_thread=False
        )

        @contextmanager
        def _busy_hold(
            s: str,
            g: str,
            _orig: object = orig_hold_s,
            _ev: threading.Event = got_hold,
            _wr: sqlite3.Connection = writer_s,
        ) -> Generator[object]:
            if not _ev.is_set():
                _wr.execute("BEGIN IMMEDIATE")
                _ev.set()
            assert callable(_orig)
            with _orig(s, g) as rev:  # type: ignore[union-attr]
                yield rev

        def _rel_s(
            *args: object,
            _case: str = shutdown_case,
            _orig: object = orig_rel_s,
            _ev: threading.Event = entered_rel,
            **kwargs: object,
        ) -> tuple[int, str] | None:
            nonlocal rel_calls
            rel_calls += 1
            _ev.set()
            if _case == "retry-after-loop-exit" and rel_calls == 1:
                time.sleep(0.15)
                raise sqlite3.OperationalError("database is locked")
            assert callable(_orig)
            return cast(tuple[int, str] | None, _orig(*args, **kwargs))

        class _CtxS:
            def assemble(self, *_a: object, **_kw: object) -> TurnContext:
                return _empty_turn_context()

        class _ReplyS:
            def __init__(self, log: list[str]) -> None:
                self._log = log

            async def respond(self, *_a: object, **_kw: object) -> str:
                self._log.append("called")
                return "Okay."

        def _unlock_writer(
            _wr: sqlite3.Connection = writer_s, _ev: threading.Event = unlocked_s
        ) -> None:
            _wr.close()
            _ev.set()

        with monkeypatch.context() as mp:
            mp.setattr(data_s.store, "hold_responder_handoff", _busy_hold)
            mp.setattr(data_s.store, "release_reconnect_answer", _rel_s)
            svc_s = TextTurnService(
                store=data_s.store,
                model=data_s.model,
                context=_CtxS(),  # type: ignore[arg-type]
                responder=_ReplyS(calls_s),
            )

            async def _run_cancel(
                service: TextTurnService = svc_s,
                sid: str = sid_s,
                case_name: str = shutdown_case,
                ev_hold: threading.Event = got_hold,
                ev_rel: threading.Event = entered_rel,
            ) -> None:
                q = asyncio.create_task(
                    service.turn("Hello", "en", session_id=sid, submission_id="sh-retry")
                )
                assert await asyncio.to_thread(ev_hold.wait, 5.0)
                if case_name == "executor-drained":
                    await asyncio.get_running_loop().shutdown_default_executor()
                q.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await q
                threading.Timer(0.2, _unlock_writer).start()
                if case_name == "retry-after-loop-exit":
                    assert await asyncio.to_thread(ev_rel.wait, 5.0)

            try:
                asyncio.run(_run_cancel())
                assert unlocked_s.wait(5.0)
                row_s: object = None
                deadline_s = time.monotonic() + 3.0
                while time.monotonic() < deadline_s:
                    with sqlite3.connect(data_s.db_path) as db_s:
                        row_s = db_s.execute(
                            "SELECT reconnect_attempt_count, reconnect_attempt_token FROM turns WHERE role='user' ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                    if row_s == (0, None):
                        break
                    time.sleep(0.05)
                assert row_s == (0, None), (shutdown_case, row_s)
                assert calls_s == []
                reply_s = asyncio.run(
                    asyncio.wait_for(
                        svc_s.turn(
                            "Hello", "en", session_id=sid_s, submission_id="sh-retry"
                        ),
                        3.0,
                    )
                ).reply
                assert reply_s == "Okay."
            finally:
                if not unlocked_s.is_set():
                    writer_s.close()

    # 6. P2 #6: Filename duplicated by a later claim sample is still promoted into samples[:3].
    with monkeypatch.context() as mp:
        root_c = tmp_path / "r19-collision"
        data_c, kb_c, client_c = _make_owner(root_c, mp)
        for text_c in (
            "Study cobalt",
            "Paint with cobalt",
            "Read about cobalt",
            "cobalt-notes.txt",
            "cobalt-draft.txt",
        ):
            data_c.model.add_user_statement("goal", text_c)
        raw_c = b"Cobalt worksheet."
        kb_c.ingest_bytes(raw_c, "cobalt-notes.txt", "text/plain")
        p1 = cast(
            dict[str, object],
            client_c.post(
                "/api/graph/boundaries/preview",
                json={"kind": "never_store", "value": "cobalt"},
            ).json()["preview"],
        )
        assert "cobalt-notes.txt" in cast(list[str], p1["sample_statements"])[:3]
        kb_c.ingest_bytes(raw_c, "cobalt-draft.txt", "text/plain", force=True)
        p2 = cast(
            dict[str, object],
            client_c.post(
                "/api/graph/boundaries/preview",
                json={"kind": "never_store", "value": "cobalt"},
            ).json()["preview"],
        )
        assert "cobalt-draft.txt" in cast(list[str], p2["sample_statements"])[:3]

    # 7. backup-offline-cache mutation guard: restoring a v5 PNG backup offline
    #    under an active rule succeeds (200) rather than failing 503.
    img = Image.new("RGB", (300, 100), "white")
    ImageDraw.Draw(img).text((20, 40), "Cobalt", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_raw = buf.getvalue()
    for rule_term, keep_file in (("orchid", True), ("cobalt", False)):
        with monkeypatch.context() as mp:
            src_o = tmp_path / f"r19-off-src-{rule_term}"
            src_o.mkdir()
            d_src = DataSovereignty(src_o)
            kb_src = ResearchKB(src_o, embedder=SemanticEmbedder())
            did_o = int(kb_src.ingest_bytes(png_raw, "scan.png", "image/png")["document_id"])
            det_o = kb_src.document(did_o)
            assert det_o is not None
            for blk in cast(list[dict[str, object]], det_o["blocks"]):
                assert kb_src.correct_block(did_o, str(blk["anchor"]), "Reviewed garden worksheet.")
            snap_o = d_src.export_snapshot()
            snap_o["research_original_texts"] = {str(did_o): "Cobalt"}
            snap_o["research_original_texts_version"] = 5
            snap_o["research_original_text_versions"] = {str(did_o): 5}

            dst_o = tmp_path / f"r19-off-dst-{rule_term}"
            _d_dst, _kb_dst, client_o = _make_owner(dst_o, mp)
            assert _apply_with_token(client_o, rule_term) == (0, 0)
            empty_o = tmp_path / f"r19-off-tess-{rule_term}"
            empty_o.mkdir()
            mp.setenv("TESSDATA_PREFIX", str(empty_o))
            res_o = client_o.post(
                "/api/data/restore",
                files={
                    "file": (
                        "backup.json",
                        json.dumps(snap_o).encode("utf-8"),
                        "application/json",
                    )
                },
            )
            assert res_o.status_code == 200, (rule_term, res_o.text)
            assert _has_bytes(client_o, dst_o, png_raw) == (keep_file, keep_file)


def test_r20_html_visibility_stable_anchors_legacy_restore_apostrophes_and_provider_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regressions for Wave 1 R20 P1 #1-#6, P2 #7, and P2 #9 mutation guards."""
    import base64
    import json
    import time

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.dialogue.text_turn import (
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.server import app as server_app

    def _make_owner(
        root: Path, mp: pytest.MonkeyPatch
    ) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def _has_bytes(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        exp = cast(dict[str, object], client.get("/api/data/export").json())
        files = cast(list[dict[str, object]], exp["files"])
        in_export = any(
            base64.b64decode(str(f["content_base64"])) == raw for f in files
        )
        docs = cast(
            list[dict[str, object]],
            ResearchKB(root, embedder=SemanticEmbedder()).export_all()["documents"],
        )
        in_lib = any(
            base64.b64decode(str(d["artifact_base64"])) == raw for d in docs
        )
        return in_export, in_lib

    def _apply_with_token(client: HttpTestClient, term: str) -> tuple[int, int]:
        rule = {"kind": "never_store", "value": term}
        prev = cast(
            dict[str, object],
            client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
        )
        resp = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": prev["total"],
                "expected_research_documents": prev["research_documents"],
                "expected_approval_token": prev["approval_token"],
            },
        )
        assert resp.status_code == 200, resp.text
        removed = cast(dict[str, int], resp.json()["removed"])
        return (
            cast(int, prev["research_documents"]),
            int(removed["research_documents_removed"]),
        )

    # 1. Hidden elements, styled-away text and invalid control values are source text and match.
    vis_cases = (
        ("inline-hidden", "<p>Co<span hidden>unused</span>balt</p>", "cobalt", True),
        ("hidden-li", "<ul><li hidden>Garden<li>Cobalt</ul>", "cobalt", True),
        ("implicit-p", "<p hidden>Garden<p>Cobalt", "cobalt", True),
        ("textarea-rcdata", "<textarea>With <span hidden>Cobalt</span> tags</textarea>", "cobalt", True),
        ("space-padded-type", '<input type=" hidden " value="Cobalt">', "cobalt", True),
        ("unknown-type", '<input type="unknown" value="Cobalt">', "cobalt", True),
        ("unknown-type-placeholder", '<input type="unknown" placeholder="Cobalt">', "cobalt", True),
        ("inline-display-none", '<div style="display:none">Cobalt</div>', "cobalt", True),
        ("overflow-number", '<input type="number" value="1e999" placeholder="Cobalt">', "cobalt", True),
        ("non-ascii-number", '<input type="number" value="٤٢" placeholder="Cobalt">', "cobalt", True),
        ("email-multiple", '<input type="email" multiple value="garden@example.org, park@example.org" placeholder="Cobalt">', "cobalt", True),
        ("bad-date", '<input type="date" value="2025-02-30">', "2025", True),
        ("bad-leap", '<input type="date" value="2025-02-29">', "2025", True),
        ("good-leap", '<input type="date" value="2024-02-29">', "2024", True),
        ("bad-time", '<input type="time" value="25:17">', "25", True),
        ("bad-week", '<input type="week" value="2025-W78">', "2025", True),
        ("bad-month", '<input type="month" value="2025-13">', "2025", True),
        ("bad-dt", '<input type="datetime-local" value="2025-12-07T25:15">', "2025", True),
    )
    for cname, el_html, term, want in vis_cases:
        with monkeypatch.context() as mp:
            root = tmp_path / f"r20-vis-{cname}"
            _d, _kb, client = _make_owner(root, mp)
            raw = f"<main>Garden worksheet.</main>{el_html}".encode()
            up = client.post(
                "/api/research/ingest",
                files={"file": ("notes.html", raw, "text/html")},
            )
            assert up.status_code == 200, (cname, up.text)
            assert _apply_with_token(client, term) == (int(want), int(want)), cname
            assert _has_bytes(client, root, raw) == (not want, not want), cname

    # 2. P1 #2 + P1 #5: Stable anchors prevent an open correction from overwriting a
    #    different paragraph, reject edits to dropped template anchors with 404, and
    #    preserve order across two adjacent owner corrections.
    raw_shift = (
        b"<template><p>Old note.</p></template>"
        b"<p>Morning routine.</p><p>Evening routine.</p><p>Weekly plan.</p>"
    )
    with monkeypatch.context() as mp:
        root_ed = tmp_path / "r20-open-editor"
        d_ed, kb_ed, c_ed = _make_owner(root_ed, mp)
        did_ed = int(kb_ed.ingest_bytes(raw_shift, "notes.html", "text/html")["document_id"])
        with d_ed.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (did_ed,))
                conn.execute(
                    """
                    INSERT INTO research_blocks
                      (doc_id, anchor, heading, text, extraction_method, confidence, needs_review, edited_at)
                    VALUES
                      (?, 'section-document-block-1', NULL, 'Old note.', 'digital', 1.0, 0, NULL),
                      (?, 'section-document-block-2', NULL, 'Morning routine.', 'digital', 1.0, 0, NULL),
                      (?, 'section-document-block-3', NULL, 'Call Sam at five.', 'owner_edit', 1.0, 0, '2026-12-13T00:00:00Z'),
                      (?, 'section-document-block-4', NULL, 'Weekly plan.', 'digital', 1.0, 0, NULL)
                    """,
                    (did_ed, did_ed, did_ed, did_ed),
                )
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                    (did_ed,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_ed,),
                )
        # First library read triggers refresh.
        assert c_ed.get("/api/research").status_code == 200
        # Open editor PATCHing Morning's original anchor (-2) updates Morning, NOT Sam (-3).
        patch_ok = c_ed.patch(
            f"/api/research/{did_ed}/blocks/section-document-block-2",
            json={"text": "Breakfast at nine."},
        )
        assert patch_ok.status_code == 200, patch_ok.text
        # Dropped template anchor (-1) is never reused and returns 404.
        patch_gone = c_ed.patch(
            f"/api/research/{did_ed}/blocks/section-document-block-1",
            json={"text": "Should not overwrite anything."},
        )
        assert patch_gone.status_code == 404
        det_ed = cast(
            dict[str, object], c_ed.get(f"/api/research/{did_ed}").json()["document"]
        )
        assert [
            str(b["text"]) for b in cast(list[dict[str, object]], det_ed["blocks"])
        ] == ["Breakfast at nine.", "Call Sam at five.", "Weekly plan."]

    with monkeypatch.context() as mp:
        root_adj = tmp_path / "r20-adjacent-edits"
        d_adj, kb_adj, c_adj = _make_owner(root_adj, mp)
        did_adj = int(
            kb_adj.ingest_bytes(raw_shift, "notes.html", "text/html")["document_id"]
        )
        with d_adj.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (did_adj,))
                conn.execute(
                    """
                    INSERT INTO research_blocks
                      (doc_id, anchor, heading, text, extraction_method, confidence, needs_review, edited_at)
                    VALUES
                      (?, 'section-document-block-1', NULL, 'Old note.', 'digital', 1.0, 0, NULL),
                      (?, 'section-document-block-2', NULL, 'Breakfast at nine.', 'owner_edit', 1.0, 0, '2026-12-13T00:00:00Z'),
                      (?, 'section-document-block-3', NULL, 'Bedtime at ten.', 'owner_edit', 1.0, 0, '2026-12-13T00:00:01Z'),
                      (?, 'section-document-block-4', NULL, 'Weekly plan.', 'digital', 1.0, 0, NULL)
                    """,
                    (did_adj, did_adj, did_adj, did_adj),
                )
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                    (did_adj,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_adj,),
                )
        det_adj = cast(
            dict[str, object], c_adj.get(f"/api/research/{did_adj}").json()["document"]
        )
        assert [
            str(b["text"]) for b in cast(list[dict[str, object]], det_adj["blocks"])
        ] == ["Breakfast at nine.", "Bedtime at ten.", "Weekly plan."]

    # 3. P1 #3 + P1 #4 + P2 #9 (`no-export-refresh`):
    #    (a) Direct first GET /api/data/export on a stale v5 HTML DB refreshes blocks;
    #    (b) Restoring a genuine stale v5 backup under an active rule (and before rule)
    #        rebuilds blocks and clears stale search citations;
    #    (c) Template-only historical HTML doc with no paragraphs clears stale
    #        generated blocks and citations on both upgrade and restore while keeping bytes.
    with monkeypatch.context() as mp:
        root_exp = tmp_path / "r20-direct-export"
        d_exp, kb_exp, c_exp = _make_owner(root_exp, mp)
        raw_exp = b"<main>Garden worksheet.</main><template><p>Sorrel</p></template>"
        did_exp = int(kb_exp.ingest_bytes(raw_exp, "notes.html", "text/html")["document_id"])
        with d_exp.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute(
                    """
                    INSERT INTO research_blocks
                      (doc_id, anchor, heading, text, extraction_method, confidence, needs_review)
                    VALUES (?, 'section-tpl-2', NULL, 'Cobalt sleep entry.', 'digital', 1.0, 0)
                    """,
                    (did_exp,),
                )
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                    (did_exp,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_exp,),
                )
        kb_exp.reindex(did_exp)
        first_exp = cast(dict[str, object], c_exp.get("/api/data/export").json())
        first_blocks = [
            str(b["text"])
            for b in cast(
                list[dict[str, object]],
                cast(dict[str, object], first_exp["tables"])["research_blocks"],
            )
        ]
        assert first_blocks == ["Garden worksheet."]

        # Build a genuine stale v5 backup payload with stale blocks + index and restore it
        # into fresh destinations (both with active rule and before rule).
        stale_snap = json.loads(json.dumps(first_exp))
        stale_tables = cast(dict[str, list[dict[str, object]]], stale_snap["tables"])
        stale_tables["research_blocks"].append(
            {
                "id": 99,
                "doc_id": did_exp,
                "anchor": "section-tpl-2",
                "page": None,
                "heading": None,
                "text": "Cobalt sleep entry.",
                "extraction_method": "digital",
                "confidence": 1.0,
                "needs_review": 0,
                "bbox_json": None,
                "edited_at": None,
            }
        )
        stale_snap["research_original_texts"] = {
            str(did_exp): "Garden worksheet. Cobalt sleep entry."
        }
        for doc_row in stale_tables["research_documents"]:
            doc_row.pop("blocks_extractor_version", None)
        stale_snap["research_original_texts_version"] = 5
        stale_snap["research_original_text_versions"] = {str(did_exp): 5}
        for rule_first in (True, False):
            dst_r = tmp_path / f"r20-legacy-restore-{rule_first}"
            _dr, _kbr, cr = _make_owner(dst_r, mp)
            if rule_first:
                assert _apply_with_token(cr, "cobalt") == (0, 0)
            rr = cr.post(
                "/api/data/restore",
                files={
                    "file": (
                        "r17.json",
                        json.dumps(stale_snap).encode("utf-8"),
                        "application/json",
                    )
                },
            )
            assert rr.status_code == 200, rr.text
            if not rule_first:
                assert _apply_with_token(cr, "cobalt") == (0, 0)
            assert _has_bytes(cr, dst_r, raw_exp) == (True, True)
            det_r = cast(
                dict[str, object],
                cr.get(f"/api/research/{did_exp}").json()["document"],
            )
            assert [
                str(b["text"]) for b in cast(list[dict[str, object]], det_r["blocks"])
            ] == ["Garden worksheet."]
            q_r = cast(
                dict[str, object],
                cr.get("/api/research/query", params={"q": "Cobalt sleep entry"}).json(),
            )
            assert "Cobalt" not in str(q_r["answer"])

    # Template-only HTML document (zero visible text after upgrade/restore).
    with monkeypatch.context() as mp:
        root_oh = tmp_path / "r20-only-hidden"
        d_oh, kb_oh, c_oh = _make_owner(root_oh, mp)
        raw_oh = b"<template><p>Sorrel</p></template>"
        did_oh = int(
            kb_oh.ingest_bytes(b"<p>Placeholder.</p>", "hidden.html", "text/html")[
                "document_id"
            ]
        )
        art_rel = str(
            cast(dict[str, object], kb_oh.document(did_oh))["artifact_path"]
        )
        (root_oh / art_rel).write_bytes(raw_oh)
        with d_oh.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute(
                    "UPDATE research_blocks SET text = 'Cobalt sleep entry.' WHERE doc_id = ?",
                    (did_oh,),
                )
                conn.execute(
                    "UPDATE research_original_text SET text = 'Cobalt sleep entry.', extractor_version = 5 WHERE doc_id = ?",
                    (did_oh,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_oh,),
                )
        assert _apply_with_token(c_oh, "cobalt") == (0, 0)
        assert _has_bytes(c_oh, root_oh, raw_oh) == (True, True)
        det_oh = cast(
            dict[str, object], c_oh.get(f"/api/research/{did_oh}").json()["document"]
        )
        assert cast(list[dict[str, object]], det_oh["blocks"]) == []
        q_oh = cast(
            dict[str, object],
            c_oh.get("/api/research/query", params={"q": "Cobalt sleep entry"}).json(),
        )
        assert "Cobalt" not in str(q_oh["answer"])

    # 4. P1 #6: Typographic apostrophes (U+2019) in reversed surnames never confirm in EN/ES/PT.
    typo_checks = (
        ("en", "It sounds like ", "Alex d\u2019Almeida teaches Alex d\u2019Oliveira French", "Alex d\u2019Oliveira teaches Alex d\u2019Almeida French", "French", ". Is that right?", "Yes"),
        ("es", "Parece que ", "Alex d\u2019Almeida enseña francés a Alex d\u2019Oliveira", "Alex d\u2019Oliveira enseña francés a Alex d\u2019Almeida", "francés", ". ¿Es correcto?", "Sí"),
        ("pt", "Parece que ", "Alex d\u2019Almeida ensina francês a Alex d\u2019Oliveira", "Alex d\u2019Oliveira ensina francês a Alex d\u2019Almeida", "francês", ". Entendi direito?", "Sim"),
    )
    for idx, (lang, frame, claim, reverse, topic, ending, yes_word) in enumerate(typo_checks):
        for aligned in (False, True):
            r_dir = tmp_path / f"r20-typo-{idx}-{aligned}"
            r_dir.mkdir()
            data_t = DataSovereignty(r_dir)
            sid_t = data_t.store.create_session()
            nid_t: int | None = None
            for origin in ("one", "one", "two"):
                nid_t = data_t.model.upsert_node("pattern", claim, session_id=origin)
            assert nid_t is not None
            assert data_t.model.propose(nid_t)
            ins_t = InsightService(data_t.model)
            ctx_t = ContextAssembler(
                data_t.model,
                data_t.store,
                embedder=SemanticTestEmbedder(),
                insight_service=ins_t,
            )
            refl_t = frame + (claim if aligned else reverse) + ending

            class _TypoResponder:
                def __init__(self, expected_topic: str, refl: str) -> None:
                    self._topic = expected_topic
                    self._refl = refl

                async def respond(
                    self, text: str, context: TurnContext, **_kw: object
                ) -> str:
                    if text == self._topic:
                        assert context["insight"]
                        return self._refl
                    return "OK."

            svc_t = TextTurnService(
                store=data_t.store,
                model=data_t.model,
                context=ctx_t,
                responder=_TypoResponder(topic, refl_t),
            )

            async def _run_typo(
                service: TextTurnService = svc_t,
                t: str = topic,
                lg: str = lang,
                sid: str = sid_t,
                yw: str = yes_word,
                node_pk: int = nid_t,
                expected_refl: str = refl_t,
                ins: InsightService = ins_t,
                sov: DataSovereignty = data_t,
            ) -> tuple[str, str]:
                first = await service.turn(t, lg, session_id=sid)
                assert first.reply == expected_refl
                st = str(ins.list()[0]["state"])
                await service.turn(yw, lg, session_id=sid)
                node_after = sov.model.get_node(node_pk)
                assert node_after is not None
                return st, str(node_after["status"])

            actual = asyncio.run(_run_typo())
            expected = ("shown", "proposed") if aligned else ("queued", "proposed")
            assert actual == expected, (lang, aligned, actual)

    # 5. P2 #7: Provider error + SQLite lock exceeding release timeout retries release
    #    in background, preserves the provider error, and lets the next retry succeed.
    d_pe = tmp_path / "r20-provider-lock"
    d_pe.mkdir()
    data_pe = DataSovereignty(d_pe)
    sid_pe = data_pe.store.create_session()
    rel_pe_calls = 0
    orig_rel_pe = data_pe.store.release_reconnect_answer
    provider_pe_calls = 0

    def _flaky_rel_pe(*args: object, **kwargs: object) -> tuple[int, str] | None:
        nonlocal rel_pe_calls
        rel_pe_calls += 1
        if rel_pe_calls == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_rel_pe(*args, **kwargs)  # type: ignore[arg-type]

    class _CtxPE:
        def assemble(self, *_a: object, **_kw: object) -> TurnContext:
            return _empty_turn_context()

    class _ReplyPE:
        async def respond(self, *_a: object, **_kw: object) -> str:
            nonlocal provider_pe_calls
            provider_pe_calls += 1
            if provider_pe_calls == 1:
                raise OSError("temporary provider failure")
            return "Okay."

    with monkeypatch.context() as mp:
        mp.setattr(data_pe.store, "release_reconnect_answer", _flaky_rel_pe)
        svc_pe = TextTurnService(
            store=data_pe.store,
            model=data_pe.model,
            context=_CtxPE(),  # type: ignore[arg-type]
            responder=_ReplyPE(),
        )
        res_pe = asyncio.run(
            asyncio.wait_for(
                svc_pe.turn("Hello", "en", session_id=sid_pe, submission_id="pe-1"),
                3.0,
            )
        )
        assert res_pe.reply == "Okay."
        assert rel_pe_calls >= 2
        assert provider_pe_calls == 2
        row_pe: object = None
        deadline_pe = time.monotonic() + 3.0
        while time.monotonic() < deadline_pe:
            with sqlite3.connect(data_pe.db_path) as db_pe:
                row_pe = db_pe.execute(
                    "SELECT reconnect_attempt_token FROM turns WHERE role='user' ORDER BY id DESC LIMIT 1"
                ).fetchone()
            if row_pe == (None,):
                break
            time.sleep(0.05)
        assert row_pe == (None,)


def test_r21_css_cascade_rcdata_anchor_uniqueness_unicode_names_and_cancel_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent regressions for Wave 1 R21 P1 #1-#5, P2 #6, and all P2 #7 witness mutations."""
    import base64
    import json
    import threading
    import time

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.dialogue.text_turn import (
        _empty_turn_context,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.server import app as server_app

    def _make_owner(
        root: Path, mp: pytest.MonkeyPatch
    ) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def _has_bytes(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        exp = cast(dict[str, object], client.get("/api/data/export").json())
        files = cast(list[dict[str, object]], exp["files"])
        in_export = any(
            base64.b64decode(str(f["content_base64"])) == raw for f in files
        )
        docs = cast(
            list[dict[str, object]],
            ResearchKB(root, embedder=SemanticEmbedder()).export_all()["documents"],
        )
        in_lib = any(
            base64.b64decode(str(d["artifact_base64"])) == raw for d in docs
        )
        return in_export, in_lib

    def _apply_with_token(client: HttpTestClient, term: str) -> tuple[int, int]:
        rule = {"kind": "never_store", "value": term}
        prev = cast(
            dict[str, object],
            client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
        )
        resp = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": prev["total"],
                "expected_research_documents": prev["research_documents"],
                "expected_approval_token": prev["approval_token"],
            },
        )
        assert resp.status_code == 200, resp.text
        removed = cast(dict[str, int], resp.json()["removed"])
        return (
            cast(int, prev["research_documents"]),
            int(removed["research_documents_removed"]),
        )

    # 1. Source-text erasure: author styles, hidden scopes and control values never hide a word;
    #    inline joins hold across removed markup, and RCDATA decodes exactly once.
    html_cases = (
        ("hidden-input", "<p>Co<input type=hidden value=unused>balt</p>", "cobalt", True),
        ("inline-template", "<p>Co<template>old</template>balt</p>", "cobalt", True),
        ("inline-script", "<p>Co<script type=application/json>{}</script>balt</p>", "cobalt", True),
        ("hidden-block", "<div>Co<div hidden>old</div>balt</div>", "cobalt", True),
        ("css-string", "<p style='--label:\"garden;display:none;\"'>Cobalt</p>", "cobalt", True),
        ("css-invalid-fallback", '<p style="display:none;display:nonsense">Cobalt</p>', "cobalt", True),
        ("css-variable", '<p style="--state:none;display:var(--state)">Cobalt</p>', "cobalt", True),
        ("css-class", '<style>.archived{display:none}</style><p class="archived">Cobalt</p>', "cobalt", True),
        ("css-visibility", '<p style="visibility:hidden">Cobalt</p>', "cobalt", True),
        ("css-comments", '<p style="display:/**/none">Cobalt</p>', "cobalt", True),
        ("css-important", '<p style="display:none !important; display:block">Cobalt</p>', "cobalt", True),
        ("css-order", '<p style="display:block;display:none">Cobalt</p>', "cobalt", True),
        ("hidden-override", '<p hidden style="display:block">Cobalt</p>', "cobalt", True),
        ("inner-template", "<ul><li hidden>Old<template><li>item</li></template>Cobalt</li><li>Garden</li></ul>", "cobalt", True),
        ("implicit-li-p", "<ul><li><p hidden>Old<li>Cobalt</ul>", "cobalt", True),
        ("hidden-scope", "<ul><li hidden>Old<ul><li>Cobalt</li></ul></li><li>Garden</li></ul>", "cobalt", True),
        ("implicit-td", "<table><tr><td hidden>Garden<td>Cobalt</table>", "cobalt", True),
        ("implicit-dd", "<dl><dt>Title<dd hidden>Garden<dt>Cobalt</dl>", "cobalt", True),
        ("implicit-option", '<select size="3"><option hidden>Garden<option>Cobalt</select>', "cobalt", True),
        ("title-single-decode-lit", "<head><title>Co&amp;#98;alt</title></head>", "cobalt", False),
        ("title-single-decode-vis", "<head><title>Co&#98;alt</title></head>", "cobalt", True),
        ("textarea-single-decode-lit", "<textarea>Co&amp;#98;alt</textarea>", "cobalt", False),
        ("textarea-single-decode-vis", "<textarea>Co&#98;alt</textarea>", "cobalt", True),
        ("number-final-nl", '<input type="number" value="12&#10;" placeholder="Cobalt">', "cobalt", True),
        ("date-final-nl", '<input type="date" value="2025-07-24&#10;">', "2025", True),
        ("time-final-nl", '<input type="time" value="15:17&#10;">', "17", True),
        ("dt-final-nl", '<input type="datetime-local" value="2025-07-24T15:17&#10;">', "2025", True),
        ("five-digit-date", '<input type="date" value="10000-07-24">', "10000", True),
    )
    for cname, frag, term, want in html_cases:
        with monkeypatch.context() as mp:
            root = tmp_path / f"r21-html-{cname}"
            _d, _kb, client = _make_owner(root, mp)
            raw = f"<!doctype html><main>Garden worksheet.</main>{frag}".encode()
            up = client.post(
                "/api/research/ingest",
                files={"file": ("notes.html", raw, "text/html")},
            )
            assert up.status_code == 200, (cname, up.text)
            assert _apply_with_token(client, term) == (int(want), int(want)), cname
            assert _has_bytes(client, root, raw) == (not want, not want), cname

    # Cache-version invalidation witness: a stale v9 cache naming a word the original lacks
    # is re-read from the original, so the unrelated upload is preserved.
    with monkeypatch.context() as mp:
        root_cv = tmp_path / "r21-cache-v10"
        d_cv, kb_cv, c_cv = _make_owner(root_cv, mp)
        raw_cv = b"<main>Garden worksheet.</main><p>Sorrel</p>"
        did_cv = int(kb_cv.ingest_bytes(raw_cv, "notes.html", "text/html")["document_id"])
        with d_cv.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute(
                    "UPDATE research_original_text SET text = 'Garden worksheet. Cobalt', extractor_version = 9 WHERE doc_id = ?",
                    (did_cv,),
                )
        assert _apply_with_token(c_cv, "cobalt") == (0, 0)
        assert _has_bytes(c_cv, root_cv, raw_cv) == (True, True)

    # 2. P1 #3 + P2 #7 reserve witness:
    #    (a) Duplicate template + visible paragraph retires template anchor (404)
    #        both on PATCH-first and read-first, keeping visible anchor intact;
    #    (b) Historical-anchor reservation prevents a dropped template anchor from
    #        being reused on a newly-merged visible paragraph (404).
    for read_first in (False, True):
        for duplicate_txt in (True, False):
            with monkeypatch.context() as mp:
                root_ed = tmp_path / f"r21-old-ed-{read_first}-{duplicate_txt}"
                d_ed, kb_ed, c_ed = _make_owner(root_ed, mp)
                tpl_txt = "Daily routine." if duplicate_txt else "Draft item."
                raw_ed = f"<template><p>{tpl_txt}</p></template><p>Daily routine.</p>".encode()
                did_ed = int(kb_ed.ingest_bytes(raw_ed, "notes.html", "text/html")["document_id"])
                with d_ed.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                    with conn:
                        conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (did_ed,))
                        conn.execute(
                            """
                            INSERT INTO research_blocks
                              (doc_id, anchor, heading, text, extraction_method, confidence, needs_review)
                            VALUES
                              (?, 'section-document-block-1', NULL, ?, 'digital', 1.0, 0),
                              (?, 'section-document-block-2', NULL, 'Daily routine.', 'digital', 1.0, 0)
                            """,
                            (did_ed, tpl_txt, did_ed),
                        )
                        conn.execute(
                            "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                            (did_ed,),
                        )
                        conn.execute(
                            "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                            (did_ed,),
                        )
                if read_first:
                    assert c_ed.get("/api/research").status_code == 200
                patch_r = c_ed.patch(
                    f"/api/research/{did_ed}/blocks/section-document-block-1",
                    json={"text": "Call Sam at five."},
                )
                assert patch_r.status_code == 404, (read_first, duplicate_txt, patch_r.status_code)
                det_ed = cast(
                    dict[str, object],
                    c_ed.get(f"/api/research/{did_ed}").json()["document"],
                )
                after_ed = [
                    (str(b["anchor"]), str(b["text"]))
                    for b in cast(list[dict[str, object]], det_ed["blocks"])
                ]
                assert after_ed == [("section-document-block-2", "Daily routine.")]

    with monkeypatch.context() as mp:
        root_res = tmp_path / "r21-reserve"
        d_res, kb_res, c_res = _make_owner(root_res, mp)
        raw_res = b"<template><p>Draft only.</p></template><p>Co<span hidden>unused</span>balt</p>"
        did_res = int(kb_res.ingest_bytes(raw_res, "notes.html", "text/html")["document_id"])
        with d_res.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (did_res,))
                conn.execute(
                    """
                    INSERT INTO research_blocks
                      (doc_id, anchor, heading, text, extraction_method, confidence, needs_review)
                    VALUES
                      (?, 'section-document-block-1', NULL, 'Draft only.', 'digital', 1.0, 0),
                      (?, 'section-document-block-2', NULL, 'Co', 'digital', 1.0, 0),
                      (?, 'section-document-block-3', NULL, 'balt', 'digital', 1.0, 0)
                    """,
                    (did_res, did_res, did_res),
                )
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = 5 WHERE doc_id = ?",
                    (did_res,),
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = 5 WHERE id = ?",
                    (did_res,),
                )
        det_res0 = cast(
            dict[str, object], c_res.get(f"/api/research/{did_res}").json()["document"]
        )
        assert [
            str(b["text"]) for b in cast(list[dict[str, object]], det_res0["blocks"])
        ] == ["Cobalt"]
        p_res = c_res.patch(
            f"/api/research/{did_res}/blocks/section-document-block-1",
            json={"text": "Edited draft."},
        )
        assert p_res.status_code == 404
        det_res1 = cast(
            dict[str, object], c_res.get(f"/api/research/{did_res}").json()["document"]
        )
        assert [
            str(b["text"]) for b in cast(list[dict[str, object]], det_res1["blocks"])
        ] == ["Cobalt"]

    # 3. P1 #4: R20 split `Co` + `balt` followed by edited evening paragraph keeps
    #    `Cobalt`, `Call Sam at five.`, `Weekly plan.` on both upgrade and restore.
    raw_gap = b"<p>Co<span hidden>unused</span>balt</p><p>Evening routine.</p><p>Weekly plan.</p>"
    for mode_g in ("upgrade", "restore"):
        with monkeypatch.context() as mp:
            root_g = tmp_path / f"r21-gap-{mode_g}"
            d_g, kb_g, c_g = _make_owner(root_g, mp)
            did_g = int(kb_g.ingest_bytes(raw_gap, "notes.html", "text/html")["document_id"])
            snap_g = d_g.export_snapshot()
            snap_tables_g = cast(dict[str, list[dict[str, object]]], snap_g["tables"])
            snap_tables_g["research_blocks"] = [
                {"id": 1, "doc_id": did_g, "anchor": "section-document-block-1", "page": None, "heading": None, "text": "Co", "extraction_method": "digital", "confidence": 1.0, "needs_review": 0, "bbox_json": None, "edited_at": None},
                {"id": 2, "doc_id": did_g, "anchor": "section-document-block-2", "page": None, "heading": None, "text": "balt", "extraction_method": "digital", "confidence": 1.0, "needs_review": 0, "bbox_json": None, "edited_at": None},
                {"id": 3, "doc_id": did_g, "anchor": "section-document-block-3", "page": None, "heading": None, "text": "Call Sam at five.", "extraction_method": "owner_edit", "confidence": 1.0, "needs_review": 0, "bbox_json": None, "edited_at": "2026-12-13T00:00:00Z"},
                {"id": 4, "doc_id": did_g, "anchor": "section-document-block-4", "page": None, "heading": None, "text": "Weekly plan.", "extraction_method": "digital", "confidence": 1.0, "needs_review": 0, "bbox_json": None, "edited_at": None},
            ]
            snap_g["research_original_texts"] = {str(did_g): "Co\nbalt\nEvening routine.\nWeekly plan."}
            for doc_row in snap_tables_g["research_documents"]:
                doc_row.pop("blocks_extractor_version", None)
            snap_g["research_original_texts_version"] = 8
            snap_g["research_original_text_versions"] = {str(did_g): 8}
            if mode_g == "upgrade":
                with d_g.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                    with conn:
                        conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (did_g,))
                        for row_g in snap_tables_g["research_blocks"]:
                            conn.execute(
                                """
                                INSERT INTO research_blocks
                                  (doc_id, anchor, heading, text, extraction_method, confidence, needs_review, edited_at)
                                VALUES (?, ?, NULL, ?, ?, 1.0, 0, ?)
                                """,
                                (did_g, row_g["anchor"], row_g["text"], row_g["extraction_method"], row_g["edited_at"]),
                            )
                        conn.execute(
                            "UPDATE research_original_text SET extractor_version = 8 WHERE doc_id = ?",
                            (did_g,),
                        )
                        conn.execute(
                            "UPDATE research_documents SET blocks_extractor_version = 8 WHERE id = ?",
                            (did_g,),
                        )
            else:
                dst_g = tmp_path / "r21-gap-restore-dst"
                _dg2, _kbg2, c_g = _make_owner(dst_g, mp)
                res_g = c_g.post(
                    "/api/data/restore",
                    files={"file": ("r20.json", json.dumps(snap_g).encode("utf-8"), "application/json")},
                )
                assert res_g.status_code == 200, res_g.text
            det_g = cast(dict[str, object], c_g.get(f"/api/research/{did_g}").json()["document"])
            assert [
                str(b["text"]) for b in cast(list[dict[str, object]], det_g["blocks"])
            ] == ["Cobalt", "Call Sam at five.", "Weekly plan."], mode_g

    # 4. P1 #5 + P2 #7 apostrophe witness: multiscript Unicode surnames (Czech EN/ES/PT,
    #    Cyrillic, Greek) and U+02BC modifier-letter apostrophe never confirm when reversed.
    unicode_checks = (
        ("en", "It sounds like ", ("Alex Černý", "Alex Žlutý"), "{} teaches {} French", "French", ". Is that right?", "Yes"),
        ("es", "Parece que ", ("Alex Černý", "Alex Žlutý"), "{} enseña francés a {}", "francés", ". ¿Es correcto?", "Sí"),
        ("pt", "Parece que ", ("Alex Černý", "Alex Žlutý"), "{} ensina francês a {}", "francês", ". Entendi direito?", "Sim"),
        ("en", "It sounds like ", ("Alex Иванов", "Alex Петров"), "{} teaches {} French", "French", ". Is that right?", "Yes"),
        ("en", "It sounds like ", ("Alex Νικολάου", "Alex Παππάς"), "{} teaches {} French", "French", ". Is that right?", "Yes"),
        ("en", "It sounds like ", ("Alex d\u02bcAlmeida", "Alex d\u02bcOliveira"), "{} teaches {} French", "French", ". Is that right?", "Yes"),
        ("en", "It sounds like ", ("Alex d\u2018Almeida", "Alex d\u2018Oliveira"), "{} teaches {} French", "French", ". Is that right?", "Yes"),
    )
    for idx_u, (lang_u, frame_u, pair_u, pat_u, topic_u, end_u, yes_u) in enumerate(unicode_checks):
        for aligned_u in (False, True):
            r_dir_u = tmp_path / f"r21-uni-{idx_u}-{aligned_u}"
            r_dir_u.mkdir()
            data_u = DataSovereignty(r_dir_u)
            sid_u = data_u.store.create_session()
            claim_u = pat_u.format(*pair_u)
            nid_u: int | None = None
            for origin in ("one", "one", "two"):
                nid_u = data_u.model.upsert_node("pattern", claim_u, session_id=origin)
            assert nid_u is not None
            assert data_u.model.propose(nid_u)
            ins_u = InsightService(data_u.model)
            ctx_u = ContextAssembler(
                data_u.model,
                data_u.store,
                embedder=SemanticTestEmbedder(),
                insight_service=ins_u,
            )
            refl_u = frame_u + pat_u.format(*(pair_u if aligned_u else pair_u[::-1])) + end_u

            class _UniResponder:
                def __init__(self, expected_topic: str, refl: str) -> None:
                    self._topic = expected_topic
                    self._refl = refl

                async def respond(
                    self, text: str, context: TurnContext, **_kw: object
                ) -> str:
                    if text == self._topic:
                        assert context["insight"]
                        return self._refl
                    return "OK."

            svc_u = TextTurnService(
                store=data_u.store,
                model=data_u.model,
                context=ctx_u,
                responder=_UniResponder(topic_u, refl_u),
            )

            async def _run_uni(
                service: TextTurnService = svc_u,
                t: str = topic_u,
                lg: str = lang_u,
                sid: str = sid_u,
                yw: str = yes_u,
                node_pk: int = nid_u,
                expected_refl: str = refl_u,
                ins: InsightService = ins_u,
                sov: DataSovereignty = data_u,
            ) -> tuple[str, str]:
                first = await service.turn(t, lg, session_id=sid)
                assert first.reply == expected_refl
                st = str(ins.list()[0]["state"])
                await service.turn(yw, lg, session_id=sid)
                node_after = sov.model.get_node(node_pk)
                assert node_after is not None
                return st, str(node_after["status"])

            actual_u = asyncio.run(_run_uni())
            expected_u = ("shown", "proposed") if aligned_u else ("queued", "proposed")
            assert actual_u == expected_u, (idx_u, lang_u, aligned_u, actual_u)

    # 5. P2 #6: Cancelling while ordinary lease release is blocked on SQLite still
    #    retries release in the worker thread through unlock, and transient SQLite
    #    locks during automatic re-admission retry cleanly instead of raising.
    d_cr = tmp_path / "r21-cancel-during-release"
    d_cr.mkdir()
    data_cr = DataSovereignty(d_cr)
    sid_cr = data_cr.store.create_session()
    entered_cr = threading.Event()
    rel_cr_calls = 0
    orig_rel_cr = data_cr.store.release_reconnect_answer
    prov_cr_calls = 0

    def _flaky_cancel_rel(*args: object, **kwargs: object) -> tuple[int, str] | None:
        nonlocal rel_cr_calls
        rel_cr_calls += 1
        entered_cr.set()
        if rel_cr_calls == 1:
            time.sleep(0.15)
            raise sqlite3.OperationalError("database is locked")
        return orig_rel_cr(*args, **kwargs)  # type: ignore[arg-type]

    class _CtxCR:
        def assemble(self, *_a: object, **_kw: object) -> TurnContext:
            return _empty_turn_context()

    class _ReplyCR:
        async def respond(self, *_a: object, **_kw: object) -> str:
            nonlocal prov_cr_calls
            prov_cr_calls += 1
            if prov_cr_calls == 1:
                raise OSError("temporary provider failure")
            return "Okay."

    with monkeypatch.context() as mp:
        mp.setattr(data_cr.store, "release_reconnect_answer", _flaky_cancel_rel)
        svc_cr = TextTurnService(
            store=data_cr.store,
            model=data_cr.model,
            context=_CtxCR(),  # type: ignore[arg-type]
            responder=_ReplyCR(),
        )

        async def _cancel_mid_release() -> None:
            t_cr = asyncio.create_task(
                svc_cr.turn("Hello", "en", session_id=sid_cr, submission_id="cr-1")
            )
            assert await asyncio.to_thread(entered_cr.wait, 5.0)
            t_cr.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_cr

        asyncio.run(_cancel_mid_release())
        row_cr: object = None
        deadline_cr = time.monotonic() + 3.0
        while time.monotonic() < deadline_cr:
            with sqlite3.connect(data_cr.db_path) as db_cr:
                row_cr = db_cr.execute(
                    "SELECT reconnect_attempt_count, reconnect_attempt_token FROM turns WHERE role='user' ORDER BY id DESC LIMIT 1"
                ).fetchone()
            if row_cr == (1, None):
                break
            time.sleep(0.05)
        assert row_cr == (1, None)
        assert rel_cr_calls >= 2
        retry_cr = asyncio.run(
            asyncio.wait_for(
                svc_cr.turn("Hello", "en", session_id=sid_cr, submission_id="cr-1"),
                3.0,
            )
        ).reply
        assert retry_cr == "Okay."
        assert prov_cr_calls == 2

    # Drained-executor re-admission lock retry: transient OperationalError inside
    # _admit_attempt retries cleanly until unlocked instead of surfacing to caller.
    d_ad = tmp_path / "r21-admit-lock-retry"
    d_ad.mkdir()
    data_ad = DataSovereignty(d_ad)
    sid_ad = data_ad.store.create_session()
    admit_calls = 0
    orig_admit = data_ad.store.admit_reconnect_answer

    def _flaky_admit(*args: object, **kwargs: object) -> bool:
        nonlocal admit_calls
        admit_calls += 1
        if admit_calls == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_admit(*args, **kwargs)  # type: ignore[arg-type]

    class _ReplyAD:
        async def respond(self, *_a: object, **_kw: object) -> str:
            return "Okay."

    with monkeypatch.context() as mp:
        mp.setattr(data_ad.store, "admit_reconnect_answer", _flaky_admit)
        svc_ad = TextTurnService(
            store=data_ad.store,
            model=data_ad.model,
            context=_CtxCR(),  # type: ignore[arg-type]
            responder=_ReplyAD(),
        )
        res_ad = asyncio.run(
            asyncio.wait_for(
                svc_ad.turn("Hello", "en", session_id=sid_ad, submission_id="ad-1"),
                3.0,
            )
        )
        assert res_ad.reply == "Okay."
        assert admit_calls >= 2


def test_r22_single_parse_css_cascade_three_gen_anchors_unicode_names_and_handoff_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from threading import Event

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.dialogue.handoff import run_with_handoff_guard
    from therapy.knowledge import research_ingest
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.server import app as server_app

    # Every text node matches whatever its styles; block elements stay separate units.
    examples = (
        ('<style media="print">.n{display:none}</style><p class=n>Cobalt', True),
        ('<style>body .n{display:none}</style><p class=n>Cobalt', True),
        ('<style>html .n{display:none}</style><p class=n>Cobalt', True),
        ('<style>:root .n{display:none}</style><p class=n>Cobalt', True),
        ('<p style="display:none;display:var(--missing)">Cobalt', True),
        ('<div style="--tone:block;--mode:var(--tone)"><p style="--tone:none;display:var(--mode)">Cobalt', True),
        ('<p style="display:none !IMPORTANT;display:block">Cobalt', True),
        ('<details><summary>Contents</summary><p>Cobalt</p></details>', True),
        ('<details><div><summary>Cobalt</summary></div><summary>Contents</summary></details>', True),
        ('<details><summary>Contents</summary><summary>Cobalt</summary></details>', True),
        ('<details open><summary>Contents</summary><p>Cobalt</p></details>', True),
        ('<p hidden><span>Draft<div>Cobalt</div>', True),
        ('<table><tr hidden><td>Draft<tr><td>Cobalt</table>', True),
        ('<p>Co<span style="display:block flow">balt</span></p>', True),
        ('<style>.a > .b p{display:none}</style><div class=a><div class=b><div class=b><p>Cobalt', True),
        ('<style>[data-tags~=old]{display:none}</style><p data-tags="new old">Cobalt', True),
        ('<style>@media print, screen {.n{display:none}}</style><p class=n>Cobalt', True),
        ('<style media="not print">.n{display:none}</style><p class=n>Cobalt', True),
        ('<style media="not screen">.n{display:none}</style><p class=n>Cobalt', True),
        ('<style>@layer notes {.n{display:none}}</style><p class=n>Cobalt', True),
        (r'<p style="display:n\6f ne">Cobalt', True),
        ('<h2 hidden>Draft<h1>Cobalt', True),
        ('<p>Co</br>balt</p>', False),
        ('<div popover>Cobalt</div>', True),
        ('<style>table > tr{display:none}</style><table><tr><td>Cobalt</table>', True),
        ('<table hidden><tr>Cobalt<td>Draft</table>', True),
        ('<p hidden style="display:revert">Cobalt', True),
        ('Co<div style="display:contents">balt</div>', False),
        ('Co<div style="display:inline-block">balt</div>', False),
        ('<table><caption hidden>Draft<tr><td>Cobalt</table>', True),
        ('<table><colgroup hidden><col><tr><td>Cobalt</table>', True),
        ('<p style="--a:var(--b);--b:var(--a);display:var(--a, none)">Cobalt', True),
        ('<style>.a + :is(.b,.c){display:none}</style><p class=a>Draft<p class=b>Cobalt', True),
        ('<style>.a ~ :where(p.b){display:none}.b{display:block}</style><p class=a>Draft<p><p class=b>Cobalt', True),
        ('<div style="visibility:hidden">Draft<p style="visibility:visible">Cobalt</p></div>', True),
        ('<style>.notes > p{display:none}</style><main class=notes><section><p>Cobalt</p></section></main>', True),
        ('<style>.notes > p{display:none}</style><main class=notes><p>Cobalt</p></main>', True),
        ('<style>#NOTE{display:none}</style><p id=note>Cobalt', True),
        ('<!doctype html><style>#NOTE{display:none}</style><p id=note>Cobalt', True),
        ('\ufeff<style>body .n{display:none}</style><p class=n>Cobalt', True),
    )
    for i, (fragment, matches) in enumerate(examples):
        root = tmp_path / f"html-{i}"
        root.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(root))
            _reset_app_singletons()
            data = DataSovereignty(root)
            kb = ResearchKB(root, embedder=SemanticEmbedder())
            mp.setattr(server_app, "_model", lambda model=data.model: model)
            mp.setattr(server_app, "_research", lambda library=kb: library)
            client = cast(HttpTestClient, TestClient(server_app.app))
            raw = (fragment + "<main>Garden worksheet.</main>").encode()
            result = kb.ingest_bytes(raw, "notes.html", "text/html")
            artifact = next((root / "research" / "sources").glob("*"))
            rule = {"kind": "never_store", "value": "Cobalt"}
            preview = cast(
                dict[str, object],
                client.post("/api/graph/boundaries/preview", json=rule).json()["preview"],
            )
            assert preview["research_documents"] == int(matches), fragment
            response = client.post(
                "/api/graph/boundaries",
                json={
                    **rule,
                    "expected_total": preview["total"],
                    "expected_research_documents": preview["research_documents"],
                    "expected_approval_token": preview["approval_token"],
                },
            )
            assert response.status_code == 200, (fragment, response.text)
            assert artifact.exists() is not matches, fragment
            assert (kb.document(int(result["document_id"])) is None) == matches, fragment
            exported = cast(list[dict[str, str]], client.get("/api/data/export").json()["files"])
            assert any(item["path"].startswith("research/sources/") for item in exported) is not matches, fragment

    builder = research_ingest._HTMLTreeBuilder  # pyright: ignore[reportPrivateUsage]

    class LegacyHTMLTreeBuilder(research_ingest._HTMLTreeBuilder):  # pyright: ignore[reportPrivateUsage]
        pass

    monkeypatch.setattr(LegacyHTMLTreeBuilder, "RCDATA_CONTENT_ELEMENTS", (), raising=False)

    for tokenizer in (builder, LegacyHTMLTreeBuilder):
        with monkeypatch.context() as mp:
            mp.setattr(research_ingest, "_HTMLTreeBuilder", tokenizer)
            for tag in ("title", "textarea"):
                for literal, expected in (
                    ("Co&#98;alt", "Cobalt"),
                    ("Co&amp;#98;alt", "Co&#98;alt"),
                    ("Co<!---->balt", "Co<!---->balt"),
                    ("<style>.n{display:none}</style>", "<style>.n{display:none}</style>"),
                ):
                    raw = f"<{tag}>{literal}</{tag}><p class=n>Garden</p>".encode()
                    visible = research_ingest.extract_searchable_source_text(raw, "notes.html")
                    assert visible.splitlines() == [expected, "Garden"], (tokenizer, tag, visible)
                    assert research_ingest.extract_html_visibility_map(raw) == [
                        (True, expected), (True, "Garden")
                    ]

    root = tmp_path / "anchors"
    root.mkdir()
    monkeypatch.setenv("THERAPY_DATA_DIR", str(root))
    _reset_app_singletons()
    data = DataSovereignty(root)
    kb = ResearchKB(root, embedder=SemanticEmbedder())
    monkeypatch.setattr(server_app, "_model", lambda: data.model)
    monkeypatch.setattr(server_app, "_research", lambda: kb)
    client = cast(HttpTestClient, TestClient(server_app.app))

    def seed(
        source: str, rows: Sequence[tuple[str, bool]], producer: int
    ) -> int:
        doc_id = int(kb.ingest_bytes(source.encode(), "notes.html", "text/html")["document_id"])
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO research_blocks (doc_id, anchor, text, extraction_method) VALUES (?, ?, ?, ?)",
                [
                    (doc_id, f"section-document-block-{i}", body, "owner_edit" if edited else "digital")
                    for i, (body, edited) in enumerate(rows, 1)
                ],
            )
            conn.execute(
                "UPDATE research_documents SET blocks_extractor_version = ? WHERE id = ?",
                (producer, doc_id),
            )
        return doc_id

    def blocks(doc_id: int) -> list[tuple[str, str]]:
        response = client.get(f"/api/research/{doc_id}")
        assert response.status_code == 200, response.text
        document = cast(dict[str, object], response.json()["document"])
        return [(row["anchor"], row["text"]) for row in cast(list[dict[str, str]], document["blocks"])]

    def token(doc_id: int) -> str:
        response = client.get(f"/api/research/{doc_id}")
        assert response.status_code == 200, response.text
        return str(cast(dict[str, object], response.json()["document"])["edit_token"])

    version_suffix = f"-v{research_ingest.HTML_BLOCK_PRODUCER_VERSION}"
    first = "section-document-block-1"
    second = "section-document-block-2"
    duplicate = "Daily routine."
    old = seed(
        "<template><p>Daily routine.</p></template><p>Daily routine.</p><p>Daily routine.</p>",
        [(duplicate, False), (duplicate, False)], 9,
    )
    url = f"/api/research/{old}/blocks/{second}"
    old_token = token(old)
    assert client.patch(
        url, json={"text": "Evening walk.", "expected_text": duplicate, "expected_document_token": old_token}
    ).status_code == 200
    assert blocks(old) == [(first, duplicate), (second, "Evening walk.")]
    assert client.patch(
        url, json={"text": "Evening run.", "expected_text": "Evening walk.", "expected_document_token": old_token}
    ).status_code == 200
    assert client.patch(
        url, json={"text": duplicate, "expected_text": "Evening walk.", "expected_document_token": old_token}
    ).status_code == 409
    assert client.patch(url, json={"text": duplicate, "expected_text": "Evening run."}).status_code == 409
    assert blocks(old) == [(first, duplicate), (second, "Evening run.")]

    retired = seed(
        "<template><p>Daily routine.</p></template><p>Daily routine.</p>"
        "<style media=print>.n{display:none}</style><p class=n>New paragraph.</p>",
        [(duplicate, False), (duplicate, False)], 5,
    )
    with monkeypatch.context() as mp:
        mp.setattr(research_ingest, "HTML_BLOCK_PRODUCER_VERSION", 10)
        assert client.get(f"/api/research/{retired}").status_code == 200
    with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
        conn.execute(
            "DELETE FROM research_blocks WHERE doc_id = ? AND text = 'New paragraph.'",
            (retired,),
        )
    retired_url = f"/api/research/{retired}/blocks/{first}"
    assert client.patch(retired_url, json={"text": "Wrong paragraph."}).status_code == 404
    refreshed = blocks(retired)
    assert refreshed[0] == (second, duplicate)
    assert len(refreshed) == 2
    assert refreshed[1][1] == "New paragraph."
    assert refreshed[1][0].endswith(version_suffix)

    plans = "<p>Morning <span hidden>old </span>plan.</p>"
    evening = "<p>Evening routine.</p>"
    for label, source, rows, expected in (
        ("changed-neighbors", plans + evening + "<p>Weekly <span hidden>old </span>plan.</p>",
         [("Morning old plan.", False), ("Call Sam at five.", True), ("Weekly old plan.", False)],
         ["Morning plan.", "Call Sam at five.", "Weekly plan."]),
        ("align-right", plans + evening,
         [("Morning old plan.", False), ("Call Sam at five.", True)],
         ["Morning plan.", "Call Sam at five."]),
        ("align-right-no-overlap", "<p>Morning plan.</p>" + evening,
         [("Unrelated archive draft.", False), ("Call Sam at five.", True)],
         ["Morning plan.", "Call Sam at five."]),
        ("combined-gap", "<p>Co<span hidden>X</span>balt</p>" + evening + "<p>Gar<span hidden>Y</span>den</p>",
         [("Co", False), ("balt", False), ("Call Sam at five.", True), ("Gar", False), ("den", False)],
         ["Cobalt", "Call Sam at five.", "Garden"]),
    ):
        doc_id = seed(source, rows, 9)
        assert [body for _, body in blocks(doc_id)] == expected, label

    stale_edit = seed(plans, [("Morning old plan.", False)], 9)
    patch_url = f"/api/research/{stale_edit}/blocks/{first}"
    assert client.patch(
        patch_url,
        json={
            "text": "From a stale editor.", "expected_text": "Morning old plan.",
            "expected_document_token": token(stale_edit),
        },
    ).status_code == 409
    assert blocks(stale_edit) == [(first, "Morning plan.")]

    ambiguous = seed(
        "<noscript><p>Daily routine.</p></noscript><p>Daily routine.</p>",
        [(duplicate, False)], 5,
    )
    assert client.patch(f"/api/research/{ambiguous}/blocks/{first}", json={"text": "Wrong."}).status_code == 404
    assert blocks(ambiguous) == [(f"{first}{version_suffix}", duplicate)]

    backup = data.export_snapshot()
    tables = cast(dict[str, list[dict[str, object]]], backup["tables"])
    for row in tables["research_blocks"]:
        if row["doc_id"] == old:
            row.update(text=duplicate, extraction_method="digital", edited_at=None)
    old_doc = next(row for row in tables["research_documents"] if row["id"] == old)
    cache_versions = cast(dict[str, int], backup["research_original_text_versions"])
    for producer_on_document in (True, False):
        if producer_on_document:
            old_doc["blocks_extractor_version"] = 9
            cache_versions[str(old)] = 11
        else:
            old_doc.pop("blocks_extractor_version")
            cache_versions[str(old)] = 9
        response = client.post(
            "/api/data/restore",
            files={"file": ("library.json", json.dumps(backup).encode(), "application/json")},
        )
        assert response.status_code == 200, response.text
        assert client.patch(retired_url, json={"text": "Still retired."}).status_code == 404
        assert client.patch(url, json={"text": "Evening walk.", "expected_text": duplicate}).status_code == 409
        assert client.patch(url, json={"text": "Evening walk."}).status_code == 409
        assert client.patch(
            url, json={"text": "Evening walk.", "expected_text": duplicate, "expected_document_token": old_token}
        ).status_code == 409
        assert blocks(old) == [(first, duplicate), (second, duplicate)]
        assert client.patch(
            url,
            json={"text": "Evening walk.", "expected_text": duplicate, "expected_document_token": token(old)},
        ).status_code == 200
        assert blocks(old) == [(first, duplicate), (second, "Evening walk.")]

    pairs = (
        ("Alex 王", "Alex 陳"), ("Alex חסון", "Alex כהן"),
        ("Alex がく", "Alex かく"), ("Alex ガク", "Alex カク"),
        ("Alex d’王", "Alex d’陳"), ("Dr. 王 明", "Dr. 王 華"),
        ("Alex Lee-Smith", "Alex Lee-Jones"), ("Alex कुमार", "Alex शर्मा"),
    )
    for language, frame, pattern, topic, question, yes in (
        ("en", "It sounds like ", "{0} teaches {1} French", "French", "Is that right?", "Yes"),
        ("es", "Parece que ", "{0} enseña francés a {1}", "francés", "¿Es correcto?", "Sí"),
        ("pt", "Parece que ", "{0} ensina francês a {1}", "francês", "Entendi direito?", "Sim"),
    ):
        for index, (one, two) in enumerate(pairs):
            claim = pattern.format(one, two)
            reflection = f"{frame}{claim}. {question}"
            reversed_reply = f"{frame}{pattern.format(two, one)}. {question}"
            insight: DeliveredInsight = {
                "insight_id": "one", "delivery_token": "delivery", "claim_kind": "node",
                "claim_id": 1, "reflection": reflection,
            }
            assert reflection_surfaced_in_reply(reflection, insight)
            assert not reflection_surfaced_in_reply(reversed_reply, insight), reversed_reply
            for aligned, reply_text in ((True, reflection), (False, reversed_reply)):
                name_root = tmp_path / f"name-{language}-{index}-{aligned}"
                name_root.mkdir()
                owner = DataSovereignty(name_root)
                session = owner.store.create_session()
                owner.model.upsert_node("pattern", claim, session_id="first")
                owner.model.upsert_node("pattern", claim, session_id="first")
                node_id = owner.model.upsert_node("pattern", claim, session_id="second")
                assert node_id is not None
                assert owner.model.propose(node_id)
                queue = InsightService(owner.model)
                context = ContextAssembler(
                    owner.model, owner.store, embedder=SemanticTestEmbedder(), insight_service=queue,
                )

                class Responder:
                    def __init__(self, subject: str, response: str) -> None:
                        self.subject = subject
                        self.response = response

                    async def respond(self, text: str, context: TurnContext, **_kw: object) -> str:
                        if text == self.subject:
                            assert context["insight"]
                            return self.response
                        return "Okay."

                service = TextTurnService(
                    store=owner.store, model=owner.model, context=context,
                    responder=Responder(topic, reply_text),
                )

                async def confirm(
                    service: TextTurnService, language: str, session: str, topic: str, yes: str,
                ) -> None:
                    await service.turn(topic, language, session_id=session)
                    await service.turn(yes, language, session_id=session)

                asyncio.run(confirm(service, language, session, topic, yes))
                node = owner.model.get_node(node_id)
                assert node is not None
                assert (queue.list()[0]["state"], node["status"]) == (
                    ("shown", "proposed") if aligned else ("queued", "proposed")
                ), reply_text

    exiting = Event()
    proceed = Event()

    @contextmanager
    def guard() -> Generator[None, None, None]:
        try:
            yield
        finally:
            exiting.set()
            assert proceed.wait(5.0)

    async def reply(_guard: None) -> str:
        return "Finished"

    async def cancel_during_exit() -> None:
        task = asyncio.create_task(run_with_handoff_guard(guard, reply))
        try:
            assert await asyncio.to_thread(exiting.wait, 5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2.0)
        finally:
            proceed.set()

    asyncio.run(cancel_during_exit())


def test_r24_layered_responsive_erasure_document_tokens_alignment_and_accented_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import json
    import unicodedata

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.dialogue import text_turn
    from therapy.knowledge import research_ingest
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
    from therapy.server import app as server_app

    version = research_ingest.HTML_BLOCK_PRODUCER_VERSION
    erasure = research_ingest.ERASURE_TEXT_VERSION

    def owner(root: Path, mp: pytest.MonkeyPatch) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def erase(client: HttpTestClient, root: Path, raw: bytes, pattern: str) -> tuple[int, int, bool, bool]:
        rule = {"kind": "never_store", "value": pattern}
        preview = cast(
            dict[str, object], client.post("/api/graph/boundaries/preview", json=rule).json()["preview"]
        )
        response = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": preview["total"],
                "expected_research_documents": preview["research_documents"],
                "expected_approval_token": preview["approval_token"],
            },
        )
        assert response.status_code == 200, response.text
        removed = int(cast(dict[str, int], response.json()["removed"])["research_documents_removed"])
        on_disk = any(
            path.is_file() and path.read_bytes() == raw for path in (root / "research" / "sources").rglob("*")
        )
        files = cast(list[dict[str, object]], client.get("/api/data/export").json()["files"])
        exported = any(base64.b64decode(str(item["content_base64"])) == raw for item in files)
        return int(cast(int, preview["research_documents"])), removed, on_disk, exported

    # 1-2. Erasure reads every text node whatever its styles, one unit at a time: a line break
    #      or a block boundary still separates words, and units never join into a phrase.
    cases: tuple[tuple[str, str | bytes, str, bool], ...] = (
        ("normal-layer", '<style>.note{display:block}@layer base{#note{display:none}}</style><p id=note class=note>Cobalt</p>', "Cobalt", True),
        ("important-layer", '<style>.note{display:none!important}@layer base{p{display:block!important}}</style><p class=note>Cobalt</p>', "Cobalt", True),
        ("hidden-layer", '<style>.note{display:none}@layer theme{#note{display:block}}</style><p id=note class=note>Cobalt</p>', "Cobalt", True),
        ("nonmatching-media", '<style media="screen and (min-width: 8000px)">p{display:none}</style><p>Cobalt</p>', "Cobalt", True),
        ("first-child", '<style>section p:first-child{display:none}</style><section><p>Cobalt</p><p>Sorrel</p></section>', "Cobalt", True),
        ("table-element", '<table hidden><div>Cobalt</div><tr><td>Draft</table>', "Cobalt", True),
        ("heading-br", '<h2>Co<br>balt</h2>', "Cobalt", False),
        ("nested-heading", '<h2 hidden><span>Draft<h3>Cobalt</h3></span></h2>', "Cobalt", True),
        ("mobile-only", '<style>@media (min-width: 601px){.m{display:none}}</style><p class=m>Cobalt</p>', "Cobalt", True),
        ("desktop-only", '<style>@media (max-width: 600px){.d{display:none}}</style><p class=d>Cobalt</p>', "Cobalt", True),
        ("cross-profile", '<style>@media (max-width: 600px){.d{display:none}}</style><p class=d>Cobalt</p>', "Cobalt garden", False),
        ("chained-range-visible", '<style>@media (320px <= width <= 1024px){p.c{display:none}}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("chained-range-hidden", '<style>@media (0px <= width <= 2000px){p.c{display:none}}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("not-unknown-feature", '<style>@media not (unknown-feature){p.c{display:none}}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("malformed-sibling", '<style>@media screen and, screen{p.c{display:none}}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("all-initial", '<style>p.c{display:none}p.c.k{all:initial}</style><p class="c k">Cobalt</p>', "Cobalt", True),
        ("revert-layer", '<style>@layer base{p.c{display:none}}p.c{display:block}p.c{display:revert-layer}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("revert-layer-custom", '<style>@layer base{p.c{--m:none}}p.c{--m:block}p.c{--m:revert-layer}p.c{display:var(--m)}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("late-sublayer", '<style>@layer a{p.c{display:none}}@layer b{p.c{display:block}}@layer a.c{p.c{display:none}}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("quoted-semicolon", '<style>[data-x="a;b"]{display:none}</style><p data-x="a;b">Cobalt</p>', "Cobalt", True),
        ("invalid-selector-list", '<style>p.c, p:bogus{display:none}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("dynamic-pseudo", '<style>p.c:not(:hover){display:none}</style><p class=c>Cobalt</p>', "Cobalt", True),
        ("foster-hidden-cell", '<table hidden><div>Sorrel<tr><td>Cobalt</table>', "Cobalt", True),
        ("foster-visible-div", '<table hidden><div>Sorrel<tr><td>Cobalt</table>', "Sorrel", True),
        ("heading-hidden-br", '<h2>Co<br style="display:none">balt</h2>', "Cobalt", False),
        ("inline-heading-br", '<h2 style="display:inline">Co<br>balt</h2>', "Cobalt", False),
        ("inline-heading-hidden-br", '<h2 style="display:inline">Co<br style="display:none">balt</h2>', "Cobalt", False),
        ("mismatched-heading-end", '<h2>Co</h3>balt', "Cobalt", False),
        ("empty-whitespace", '<style>div:empty + p.c{display:none}</style><div> </div><p class=c>Cobalt</p>', "Cobalt", True),
        ("empty-hidden-child", '<style>div:empty + p.c{display:none}</style><div><span hidden></span></div><p class=c>Cobalt</p>', "Cobalt", True),
        ("empty", '<style>div:empty + p.c{display:none}</style><div></div><p class=c>Cobalt</p>', "Cobalt", True),
        ("nth-child-of", '<style>p:nth-child(2 of .x){display:none}</style><div><p class=x>Sorrel</p><p>Draft</p><p class=x>Cobalt</p></div>', "Cobalt", True),
        ("inherited-variable", '<div style="--mode:none"><p style="display:var(--mode)">Cobalt</p></div>', "Cobalt", True),
        ("variable-cycle", '<p style="--a:var(--a, block);display:var(--a, none)">Cobalt</p>', "Cobalt", True),
        ("bom-standards", b"\xef\xbb\xbf<!doctype html><style>#NOTE{display:none}</style><p id=note>Cobalt</p><main>Garden worksheet.</main>", "Cobalt", True),
    )
    for label, fragment, pattern, matches in cases:
        with monkeypatch.context() as mp:
            root = tmp_path / f"erase-{label}"
            _data, kb, client = owner(root, mp)
            raw = fragment if isinstance(fragment, bytes) else (
                "<!doctype html><main>Garden worksheet.</main>" + fragment
            ).encode()
            kb.ingest_bytes(raw, "notes.html", "text/html")
            assert erase(client, root, raw, pattern) == (int(matches), int(matches), not matches, not matches), label

    # 3. Corrections keep their position through upgrade and restore.
    def seed(
        data: DataSovereignty, kb: ResearchKB, raw: bytes, rows: Sequence[tuple[str, bool]],
        producer: int, generated: Mapping[int, str] | None = None,
    ) -> int:
        doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO research_blocks (doc_id, anchor, text, extraction_method, edited_at, generated_text)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        doc_id, f"section-document-block-{i}", body, "owner_edit" if edited else "digital",
                        "2026-12-13T00:00:00Z" if edited else None, (generated or {}).get(i),
                    )
                    for i, (body, edited) in enumerate(rows, 1)
                ],
            )
            conn.execute(
                "UPDATE research_documents SET blocks_extractor_version = ?, retired_anchors_json = NULL WHERE id = ?",
                (producer, doc_id),
            )
            conn.execute("UPDATE research_original_text SET extractor_version = ? WHERE doc_id = ?", (producer, doc_id))
        return doc_id

    def document(client: HttpTestClient, doc_id: int) -> dict[str, object]:
        response = client.get(f"/api/research/{doc_id}")
        assert response.status_code == 200, response.text
        return cast(dict[str, object], response.json()["document"])

    def texts(client: HttpTestClient, doc_id: int) -> list[str]:
        return [str(row["text"]) for row in cast(list[dict[str, object]], document(client, doc_id)["blocks"])]

    def restore(client: HttpTestClient, snapshot: Mapping[str, object]) -> None:
        response = client.post(
            "/api/data/restore",
            files={"file": ("library.json", json.dumps(snapshot).encode(), "application/json")},
        )
        assert response.status_code == 200, response.text

    call = "Call Sam at five."
    daily = "Daily routine."
    shapes: tuple[tuple[str, bytes, list[tuple[str, bool]], list[str]], ...] = (
        (
            "three",
            b"<p><span hidden>Sunrise</span>Breakfast</p><p>Evening routine.</p>"
            b"<p><span hidden>Reports</span>Garden</p>",
            [("Sunrise", False), (call, True), ("Reports", False)],
            ["Breakfast", call, "Garden"],
        ),
        (
            "501",
            b"<p>Daily routine.</p>" * 250 + b"<p>Evening routine.</p>" + b"<p>Daily routine.</p>" * 250,
            [(daily, False)] * 250 + [(call, True)] + [(daily, False)] * 250,
            [daily] * 250 + [call] + [daily] * 250,
        ),
        (
            "501-unmatched",
            b"".join(f"<p>Fresh entry {i}.</p>".encode() for i in range(501)),
            [(call, True) if i == 250 else (f"Prior entry {i}.", False) for i in range(501)],
            [call if i == 250 else f"Fresh entry {i}." for i in range(501)],
        ),
        (
            "multi-edit",
            b"".join(b"<p>Entry %d.</p>" % i if i in (50, 300, 550) else b"<p>Daily routine.</p>" for i in range(600)),
            [(f"Fix {i}.", True) if i in (50, 300, 550) else (daily, False) for i in range(600)],
            [f"Fix {i}." if i in (50, 300, 550) else daily for i in range(600)],
        ),
    )
    for name, raw, rows, want in shapes:
        for mode in ("upgrade", "restore"):
            with monkeypatch.context() as mp:
                data, kb, client = owner(tmp_path / f"shape-{name}-{mode}", mp)
                doc_id = seed(data, kb, raw, rows, 10)
                if mode == "restore":
                    snapshot = data.export_snapshot()
                    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
                    tables["research_blocks"] = [
                        {
                            "id": i, "doc_id": doc_id, "anchor": f"section-document-block-{i}", "page": None,
                            "heading": None, "text": body, "extraction_method": "owner_edit" if edited else "digital",
                            "confidence": 1.0, "needs_review": 0, "bbox_json": None,
                            "edited_at": "2026-12-13T00:00:00Z" if edited else None,
                        }
                        for i, (body, edited) in enumerate(rows, 1)
                    ]
                    for row in tables["research_documents"]:
                        row.update(blocks_extractor_version=10, retired_anchors_json=None)
                    snapshot["research_original_text_versions"] = {str(doc_id): 10}
                    snapshot["research_original_texts_version"] = 10
                    _dst, _dst_kb, client = owner(tmp_path / f"shape-{name}-{mode}-dst", mp)
                    restore(client, snapshot)
                assert texts(client, doc_id) == want, (name, mode)

    with monkeypatch.context() as mp:
        data, kb, client = owner(tmp_path / "duplicates", mp)
        for generated in (None, {2: daily}):
            for duplicate_rows in ([(daily, False), (daily, False)], [(daily, False), ("Evening walk.", True)]):
                doc_id = seed(data, kb, b"<p>Daily routine.</p>", duplicate_rows, 10, generated)
                current = document(client, doc_id)
                token = str(current["edit_token"])
                result = texts(client, doc_id)
                if duplicate_rows[1][1]:
                    assert "Evening walk." in result, (generated, result)
                else:
                    assert result == [daily]
                assert client.patch(
                    f"/api/research/{doc_id}/blocks/section-document-block-1",
                    json={"text": "Wrong paragraph.", "expected_text": daily, "expected_document_token": token},
                ).status_code == 404, (generated, duplicate_rows)

        chain = seed(data, kb, b"<p>Morning plan.</p><p>Evening routine.</p><p>Weekly plan.</p>",
                     [("Morning old plan.", False), (call, True), ("Weekly old plan.", False)], 10)
        with monkeypatch.context() as chain_mp:
            chain_mp.setattr(research_ingest, "HTML_BLOCK_PRODUCER_VERSION", version - 1)
            assert texts(client, chain) == ["Morning plan.", call, "Weekly plan."]
        assert texts(client, chain) == ["Morning plan.", call, "Weekly plan."]

        hidden = int(kb.ingest_bytes(b"<p>Hidden later.</p>", "hidden.html", "text/html")["document_id"])
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            artifact = str(conn.execute("SELECT artifact_path FROM research_documents WHERE id = ?", (hidden,)).fetchone()[0])
            conn.execute("UPDATE research_documents SET blocks_extractor_version = ? WHERE id = ?", (version - 1, hidden))
            conn.execute("UPDATE research_original_text SET extractor_version = ? WHERE doc_id = ?", (erasure - 1, hidden))
        empty_html = b'<script>var note = "Hidden later.";</script><!-- Hidden later. -->'
        (tmp_path / "duplicates" / artifact).write_bytes(empty_html)
        assert texts(client, hidden) == []
        snapshot = data.export_snapshot()
        assert cast(dict[str, str], snapshot["research_original_texts"])[str(hidden)] == ""
        assert cast(dict[str, int], snapshot["research_original_text_versions"])[str(hidden)] == erasure
        # Offline/fileless export must still preserve the cached authoritative empty string.
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("UPDATE research_documents SET artifact_path = NULL WHERE id = ?", (hidden,))
        fileless_snapshot = data.export_snapshot()
        assert cast(dict[str, str], fileless_snapshot["research_original_texts"])[str(hidden)] == ""
        assert cast(dict[str, int], fileless_snapshot["research_original_text_versions"])[str(hidden)] == erasure
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("UPDATE research_documents SET artifact_path = ? WHERE id = ?", (artifact, hidden))
        dst, _dst_kb, dst_client = owner(tmp_path / "empty-cache-dst", mp)
        restore(dst_client, snapshot)
        with dst.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            assert tuple(conn.execute(
                "SELECT text, extractor_version FROM research_original_text WHERE doc_id = ?", (hidden,)
            ).fetchone()) == ("", erasure)
        assert erase(dst_client, tmp_path / "empty-cache-dst", empty_html, "Hidden later") == (0, 0, True, True)

    # Retired anchors stay retired through export, restore and another producer bump.
    with monkeypatch.context() as mp:
        data, kb, client = owner(tmp_path / "ledger", mp)
        ledger = seed(data, kb, b"<noscript><p>Daily routine.</p></noscript><p>Daily routine.</p>", [(daily, False)], 5)
        assert texts(client, ledger) == [daily]
        snapshot = data.export_snapshot()
        retired_rows = [
            row for row in cast(dict[str, list[dict[str, object]]], snapshot["tables"])["research_documents"]
            if row["id"] == ledger
        ]
        assert "section-document-block-1" in json.loads(str(retired_rows[0]["retired_anchors_json"]))
        ledger_dst, _dst_kb, client = owner(tmp_path / "ledger-dst", mp)
        restore(client, snapshot)

        def ledger_anchors() -> set[str]:
            with ledger_dst.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                row = conn.execute(
                    "SELECT retired_anchors_json FROM research_documents WHERE id = ?", (ledger,)
                ).fetchone()
            return set(cast(list[str], json.loads(str(row[0]))))

        assert "section-document-block-1" in ledger_anchors()
        with monkeypatch.context() as bump:
            bump.setattr(research_ingest, "HTML_BLOCK_PRODUCER_VERSION", version + 1)
            token = str(document(client, ledger)["edit_token"])
            assert client.patch(
                f"/api/research/{ledger}/blocks/section-document-block-1",
                json={"text": "Wrong.", "expected_document_token": token},
            ).status_code == 404
        assert "section-document-block-1" in ledger_anchors()

    # 4. Save, Undo and deferred Delete stay bound to the stored copy they were opened on.
    august = b"<p>Daily routine.</p><p>August notes.</p>"
    december = b"<p>Daily routine.</p><p>December notes.</p>"
    with monkeypatch.context() as mp:
        other, other_kb, _other_client = owner(tmp_path / "december-source", mp)
        other_kb.ingest_bytes(december, "december.html", "text/html")
        december_backup = other.export_snapshot()
        data, kb, client = owner(tmp_path / "editor", mp)
        doc_id = int(kb.ingest_bytes(august, "august.html", "text/html")["document_id"])
        first = f"/api/research/{doc_id}/blocks/section-document-block-1"
        august_token = str(document(client, doc_id)["edit_token"])
        assert client.patch(first, json={"text": "Frozen tab.", "expected_text": daily}).status_code == 409
        assert client.patch(
            f"/api/research/{doc_id}/blocks/missing", json={"text": "x", "expected_document_token": august_token}
        ).status_code == 404
        august_backup = data.export_snapshot()
        restore(client, december_backup)
        assert client.patch(
            first,
            json={"text": "August appointment at nine.", "expected_text": daily, "expected_document_token": august_token},
        ).status_code == 409
        assert texts(client, doc_id) == [daily, "December notes."]
        restore(client, august_backup)
        assert client.patch(
            first, json={"text": "Same bytes.", "expected_text": daily, "expected_document_token": august_token}
        ).status_code == 409
        assert client.patch(first, json={"text": "No token after restore."}).status_code == 409
        saved_token = str(document(client, doc_id)["edit_token"])
        saved = client.patch(
            first, json={"text": "Breakfast at nine.", "expected_text": daily, "expected_document_token": saved_token}
        )
        assert saved.status_code == 200, saved.text
        assert cast(dict[str, object], saved.json()["document"])["edit_token"] == saved_token
        restore(client, august_backup)
        assert client.patch(
            first, json={"text": daily, "expected_text": "Breakfast at nine.", "expected_document_token": saved_token}
        ).status_code == 409
        assert client.delete(f"/api/research/{doc_id}", params={"expected_document_token": saved_token}).status_code == 409
        assert texts(client, doc_id) == [daily, "August notes."]
        current = str(document(client, doc_id)["edit_token"])
        assert client.delete(f"/api/research/{doc_id}", params={"expected_document_token": current}).status_code == 200

        erased, erased_kb, erased_client = owner(tmp_path / "erased", mp)
        erased_id = int(erased_kb.ingest_bytes(august, "august.html", "text/html")["document_id"])
        before_erase = str(document(erased_client, erased_id)["edit_token"])
        erased.delete_all()
        reborn = ResearchKB(tmp_path / "erased", embedder=SemanticEmbedder())
        mp.setattr(server_app, "_research", lambda: reborn)
        reborn_id = int(reborn.ingest_bytes(august, "august.html", "text/html")["document_id"])
        assert erased_client.patch(
            f"/api/research/{reborn_id}/blocks/section-document-block-1",
            json={"text": "After erase.", "expected_text": daily, "expected_document_token": before_erase},
        ).status_code == 409

    # 5. People whose names differ only by accents never confirm each other's memory.
    pairs = (("Alex Peña", "Alex Pena"), ("Alex Hòa", "Alex Hóa"))
    frames = (
        ("en", "It sounds like ", "{0} teaches {1} French", "French", "Is that right?", "Yes"),
        ("es", "Parece que ", "{0} enseña francés a {1}", "francés", "¿Es correcto?", "Sí"),
        ("pt", "Parece que ", "{0} ensina francês a {1}", "francês", "Entendi direito?", "Sim"),
    )
    for form in ("NFC", "NFD"):
        for _language, frame, pattern, _topic, question, _yes in frames:
            for raw_one, raw_two in pairs:
                one = unicodedata.normalize(form, raw_one)
                two = unicodedata.normalize(form, raw_two)
                claim = pattern.format(one, two)
                for reflection in (
                    f"{frame}{claim}. {question}",
                    f"I have noticed this across 3 conversations: {claim} Does that feel accurate to you?",
                ):
                    insight: DeliveredInsight = {
                        "insight_id": "one", "delivery_token": "delivery", "claim_kind": "node",
                        "claim_id": 1, "reflection": reflection,
                    }
                    assert reflection_surfaced_in_reply(f"{frame}{claim}. {question}", insight), reflection
                    for wrong in (pattern.format(two, one), pattern.format(one, one)):
                        assert not reflection_surfaced_in_reply(f"{frame}{wrong}. {question}", insight), (form, wrong)
        possessive = "your friend {0} teaches your friend {1} French"
        named = tuple(unicodedata.normalize(form, name) for name in pairs[0])
        possessive_insight: DeliveredInsight = {
            "insight_id": "one", "delivery_token": "delivery", "claim_kind": "node", "claim_id": 1,
            "reflection": f"It sounds like {possessive.format(*named)}. Is that right?",
        }
        assert reflection_surfaced_in_reply(
            f"It sounds like {possessive.format(*named)}. Is that right?", possessive_insight
        )
        assert not reflection_surfaced_in_reply(
            f"It sounds like {possessive.format(*reversed(named))}. Is that right?", possessive_insight
        )
    drift: DeliveredInsight = {
        "insight_id": "one", "delivery_token": "delivery", "claim_kind": "node", "claim_id": 1,
        "reflection": "I have noticed this across 3 conversations: José teaches Sam French Does that feel accurate to you?",
    }
    assert reflection_surfaced_in_reply("It sounds like Jose teaches Sam French. Is that right?", drift)

    def conversation(
        root: Path, claim: str, topic: str, reply_text: str, language: str, yes: str, *, receipt: bool
    ) -> tuple[str, str]:
        root.mkdir(parents=True, exist_ok=True)
        person = DataSovereignty(root)
        session = person.store.create_session()
        node_id: int | None = None
        for origin in ("first", "first", "second"):
            node_id = person.model.upsert_node("pattern", claim, session_id=origin)
        assert node_id is not None
        assert person.model.propose(node_id)
        queue = InsightService(person.model)
        context = ContextAssembler(person.model, person.store, embedder=SemanticTestEmbedder(), insight_service=queue)

        class Responder:
            async def respond(self, text: str, context: TurnContext, **_kw: object) -> str:
                if text == topic:
                    assert context["insight"]
                    return reply_text
                return "Okay."

        service = TextTurnService(store=person.store, model=person.model, context=context, responder=Responder())

        def surfaced(*_args: object, **_kwargs: object) -> bool:
            return True

        snooze_cmd = {"en": "Not now", "es": "Ahora no", "pt": "Agora não"}.get(language, "Not now")

        async def talk() -> None:
            if receipt:
                # An R23 build accepted these replies and recorded a delivery receipt.
                with patch.object(text_turn, "reflection_surfaced_in_reply", surfaced):
                    await service.turn(topic, language, session_id=session)
            else:
                await service.turn(topic, language, session_id=session)
            await service.turn(snooze_cmd, language, session_id=session)

        asyncio.run(talk())
        node = person.model.get_node(node_id)
        assert node is not None
        return str(queue.list()[0]["state"]), str(node["status"])

    for index, (language, frame, pattern, topic, question, yes) in enumerate(frames):
        for pair_index, (one, two) in enumerate(pairs):
            claim = pattern.format(one, two)
            aligned = f"{frame}{claim}. {question}"
            reversed_reply = f"{frame}{pattern.format(two, one)}. {question}"
            base = tmp_path / f"names-{index}-{pair_index}"
            assert conversation(base / "aligned", claim, topic, aligned, language, yes, receipt=False) == (
                "snoozed", "proposed"
            )
            assert conversation(base / "reversed", claim, topic, reversed_reply, language, yes, receipt=False) == (
                "queued", "proposed"
            )
            outstanding = conversation(base / "receipt", claim, topic, reversed_reply, language, yes, receipt=True)
            assert outstanding == ("shown", "proposed"), outstanding
            assert conversation(base / "receipt-aligned", claim, topic, aligned, language, yes, receipt=True) == (
                "snoozed", "proposed"
            )


def test_r25_source_text_erasure_version_split_and_preview_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge import research_ingest
    from therapy.server import app as server_app

    producer = research_ingest.HTML_BLOCK_PRODUCER_VERSION
    erasure = research_ingest.ERASURE_TEXT_VERSION
    prefix = "<!doctype html><main>Garden worksheet.</main>"

    def owner(root: Path, mp: pytest.MonkeyPatch) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def on_disk(root: Path, raw: bytes) -> bool:
        return any(path.is_file() and path.read_bytes() == raw for path in (root / "research" / "sources").rglob("*"))

    def exported(client: HttpTestClient, raw: bytes) -> bool:
        files = cast(list[dict[str, object]], client.get("/api/data/export").json()["files"])
        return any(base64.b64decode(str(item["content_base64"])) == raw for item in files)

    def erase(client: HttpTestClient, root: Path, raw: bytes, pattern: str) -> tuple[int, int, bool, bool]:
        rule = {"kind": "never_store", "value": pattern}
        preview = cast(
            dict[str, object], client.post("/api/graph/boundaries/preview", json=rule).json()["preview"]
        )
        response = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": preview["total"],
                "expected_research_documents": preview["research_documents"],
                "expected_approval_token": preview["approval_token"],
            },
        )
        assert response.status_code == 200, response.text
        removed = int(cast(dict[str, int], response.json()["removed"])["research_documents_removed"])
        return int(cast(int, preview["research_documents"])), removed, on_disk(root, raw), exported(client, raw)

    def paragraphs(client: HttpTestClient, doc_id: int) -> list[tuple[str, str]]:
        blocks = cast(list[dict[str, object]], client.get(f"/api/research/{doc_id}").json()["document"]["blocks"])
        return [(str(block["anchor"]), str(block["text"])) for block in blocks]

    # 1. Every R24 worksheet holds the word as source text, so every one is erased.
    worksheets = (
        '<style>@supports (color: not-a-color){.note{display:none}}</style><p class=note>Cobalt</p>',
        '<style>@supports (inline-size: 5rem){.note{display:none}}</style><p class=note>Cobalt</p>',
        '<style>select:has(option:checked) + p{display:none}</style><select><option>Garden</option></select><p>Cobalt</p>',
        '<style>fieldset:has(input:disabled)+p{display:none}</style><fieldset disabled><input></fieldset><p>Cobalt</p>',
        '<style>p{display:none}</style><p style="display:revert-layer">Cobalt</p>',
        '<style>.note,div:has(:has(p)){display:none}</style><p class=note>Cobalt</p>',
        '<style>p:has(+ div + section){display:none}</style><p>Cobalt</p><div></div><section>Daily</section>',
        '<table hidden><caption>Cobalt</caption><tr><td>Garden</table>',
        '<style>p.note{display:none}@media(prefers-reduced-motion:reduce){p.note{display:block}}</style><p class=note>Cobalt</p>',
        '<style>@media (min-width:50vw){p.note{display:none}}</style><p class=note>Cobalt</p>',
        '<style>div:dir(rtl) p{display:none}</style><div dir=auto>שלום<p>Cobalt</p></div>',
    )
    matching: tuple[tuple[str, str | bytes, str], ...] = (
        *((f"worksheet-{i}", fragment, "Cobalt") for i, fragment in enumerate(worksheets)),
        ("inline-markup", "<p>Co<em>balt</em> notes</p>", "Cobalt"),
        ("image-alt", '<img alt="Cobalt">', "Cobalt"),
        ("input-value", '<input value="Cobalt">', "Cobalt"),
        ("aria-label", '<button aria-label="Cobalt">Go</button>', "Cobalt"),
        ("meta-description", '<meta name="description" content="Cobalt">', "Cobalt"),
        ("css-content", '<style>p::after{content:"Cobalt"}</style>', "Cobalt"),
        ("css-content-escape", "<p style='content:\"Co\\62 alt\"'>Garden</p>", "Cobalt"),
        ("json-ld", '<script type="application/ld+json">{"@type":"Note","note":"Cobalt"}</script>', "Cobalt"),
        ("closed-details", "<details><summary>Notes</summary><p>Cobalt</p></details>", "Cobalt"),
        ("template", "<template><p>Cobalt</p></template>", "Cobalt"),
        ("noscript", "<noscript><p>Cobalt</p></noscript>", "Cobalt"),
        ("hidden-inline", "<p>Co<span hidden>x</span>balt</p>", "Cobalt"),
        ("title-rcdata", "<title>Co&#98;alt</title>", "Cobalt"),
        ("textarea-rcdata", "<textarea>Co&#98;alt</textarea>", "Cobalt"),
        ("utf8-bom", b"\xef\xbb\xbf" + (prefix + "<p>Cobalt</p>").encode(), "Cobalt"),
    )
    surviving: tuple[tuple[str, str, str], ...] = (
        ("script-code", '<script>var x = "Cobalt";</script>', "Cobalt"),
        ("style-selector", "<style>.cobalt{display:none}</style>", "cobalt"),
        ("comment", "<!-- Cobalt -->", "Cobalt"),
        (
            "names-and-links",
            '<a id="cobalt" class="cobalt" href="https://cobalt.example" data-note="cobalt">'
            "<cobalt-card>Garden</cobalt-card></a>",
            "cobalt",
        ),
        ("json-ld-link", '<script type="application/ld+json">{"url":"https://cobalt.example"}</script>', "cobalt"),
        ("separate-paragraphs", "<p>Car</p><p>pet</p>", "Carpet"),
        ("attribute-then-paragraph", '<img alt="Cobalt"><p>garden</p>', "Cobalt garden"),
        ("line-break", "<h2>Co<br>balt</h2>", "Cobalt"),
        ("rcdata-decoded-once", "<textarea>Co&amp;#98;alt</textarea>", "Cobalt"),
    )
    cases = (
        *((label, fragment, pattern, True) for label, fragment, pattern in matching),
        *((label, fragment, pattern, False) for label, fragment, pattern in surviving),
    )
    for label, fragment, pattern, matches in cases:
        with monkeypatch.context() as mp:
            root = tmp_path / f"erase-{label}"
            _data, kb, client = owner(root, mp)
            raw = fragment if isinstance(fragment, bytes) else (prefix + fragment).encode()
            doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
            if label == "utf8-bom":
                assert paragraphs(client, doc_id) == [
                    ("section-document-block-1", "Garden worksheet."), ("section-document-block-2", "Cobalt")
                ]
            want = (1, 1, False, False) if matches else (0, 0, True, True)
            assert erase(client, root, raw, pattern) == want, label

    # A byte order mark is not a paragraph: one card, at the first anchor, with no U+FEFF.
    with monkeypatch.context() as mp:
        _data, kb, client = owner(tmp_path / "bom-one-paragraph", mp)
        raw = b"\xef\xbb\xbf<!doctype html><p>Garden worksheet.</p>"
        doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
        assert paragraphs(client, doc_id) == [("section-document-block-1", "Garden worksheet.")]

    # 2. Paragraphs come from structure alone, and each paragraph and heading is itself an erasure unit.
    for fragment in (
        "<h2>Plan</h2><p>Co<span hidden>x</span>balt</p><p>Car</p><p>pet</p>",
        "<h2>Co<br>balt</h2><p>Body.</p><nav>Menu</nav><template><p>Draft</p></template>",
        "<details><summary>Notes</summary>Cobalt</details><textarea>Typed</textarea><img alt=Chart>",
    ):
        views = research_ingest.extract_html_views((prefix + fragment).encode())
        units = set(views.searchable_text.split(research_ingest.SEARCHABLE_PROFILE_SEPARATOR))
        assert views.blocks, fragment
        for block in views.blocks:
            assert block.text in units, (fragment, block.text)
            assert block.heading is None or block.heading in units, (fragment, block.heading)
            assert all(word not in block.text for word in ("Draft", "Menu")), (fragment, block.text)

    # 3. Raising the erasure text version re-reads the original without touching paragraphs or edits.
    with monkeypatch.context() as mp:
        root = tmp_path / "split"
        data, kb, client = owner(root, mp)
        raw = b"<p>Daily routine.</p><p>Evening routine.</p>"
        doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
        kb.ingest_bytes(b"Evening routine in plain text.", "notes.txt", "text/plain")
        detail = cast(dict[str, object], client.get(f"/api/research/{doc_id}").json()["document"])
        anchor = str(cast(list[dict[str, object]], detail["blocks"])[1]["anchor"])
        saved = client.patch(
            f"/api/research/{doc_id}/blocks/{anchor}",
            json={"text": "Call Sam at five.", "expected_text": "Evening routine.",
                  "expected_document_token": detail["edit_token"]},
        )
        assert saved.status_code == 200, saved.text

        def stored() -> tuple[list[tuple[object, ...]], object, tuple[object, ...]]:
            with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                rows = [
                    tuple(row) for row in conn.execute(
                        "SELECT id, anchor, text, extraction_method, edited_at, generated_text"
                        " FROM research_blocks WHERE doc_id = ? ORDER BY id",
                        (doc_id,),
                    )
                ]
                made_by = conn.execute(
                    "SELECT blocks_extractor_version FROM research_documents WHERE id = ?", (doc_id,)
                ).fetchone()[0]
                cache = tuple(conn.execute(
                    "SELECT text, extractor_version FROM research_original_text WHERE doc_id = ?", (doc_id,)
                ).fetchone())
            return rows, made_by, cache

        rows, made_by, cache = stored()
        assert (made_by, cache[1]) == (producer, erasure)
        mp.setattr(research_ingest, "ERASURE_TEXT_VERSION", erasure + 1)
        assert client.get(f"/api/research/{doc_id}").status_code == 200
        assert stored() == (rows, producer, (cache[0], erasure + 1))

        # 4. The preview counts HTML originals, and its approval binds the erasure text version.
        rule = {"kind": "never_store", "value": "Evening"}
        preview = cast(
            dict[str, object], client.post("/api/graph/boundaries/preview", json=rule).json()["preview"]
        )
        assert (preview["research_documents"], preview["html_documents"]) == (2, 1)
        mp.setattr(research_ingest, "ERASURE_TEXT_VERSION", erasure + 2)
        current = cast(
            dict[str, object], client.post("/api/graph/boundaries/preview", json=rule).json()["preview"]
        )
        assert current["approval_token"] != preview["approval_token"]
        stale = client.post(
            "/api/graph/boundaries",
            json={
                **rule,
                "expected_total": preview["total"],
                "expected_research_documents": preview["research_documents"],
                "expected_approval_token": preview["approval_token"],
            },
        )
        assert stale.status_code == 409, stale.text
        assert on_disk(root, raw)
        assert exported(client, raw)

        # Raising the paragraph producer rebuilds paragraphs and keeps the correction in place.
        mp.setattr(research_ingest, "HTML_BLOCK_PRODUCER_VERSION", producer + 1)
        rebuilt = cast(dict[str, object], client.get(f"/api/research/{doc_id}").json()["document"])
        assert [str(row["text"]) for row in cast(list[dict[str, object]], rebuilt["blocks"])] == [
            "Daily routine.", "Call Sam at five."
        ]
        assert stored()[1] == producer + 1


def test_r25_document_tokens_provenance_ambiguity_and_linear_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import json
    import sys
    from types import FrameType
    from typing import TYPE_CHECKING

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge import research as research_module
    from therapy.knowledge import research_ingest
    from therapy.server import app as server_app

    if TYPE_CHECKING:
        from _typeshed import TraceFunction

    producer = research_ingest.HTML_BLOCK_PRODUCER_VERSION
    call = "Call Sam at five."

    def owner(root: Path, mp: pytest.MonkeyPatch) -> tuple[DataSovereignty, ResearchKB, HttpTestClient]:
        root.mkdir(parents=True, exist_ok=True)
        mp.setenv("THERAPY_DATA_DIR", str(root))
        _reset_app_singletons()
        data = DataSovereignty(root)
        kb = ResearchKB(root, embedder=SemanticEmbedder())
        mp.setattr(server_app, "_model", lambda: data.model)
        mp.setattr(server_app, "_research", lambda: kb)
        return data, kb, cast(HttpTestClient, TestClient(server_app.app))

    def document(client: HttpTestClient, doc_id: int) -> dict[str, object]:
        response = client.get(f"/api/research/{doc_id}")
        assert response.status_code == 200, response.text
        return cast(dict[str, object], response.json()["document"])

    def rows_of(client: HttpTestClient, doc_id: int) -> list[tuple[str, str]]:
        blocks = cast(list[dict[str, object]], document(client, doc_id)["blocks"])
        return [(str(row["anchor"]), str(row["text"])) for row in blocks]

    def kept(client: HttpTestClient, root: Path, raw: bytes) -> tuple[bool, bool]:
        files = cast(list[dict[str, object]], client.get("/api/data/export").json()["files"])
        return (
            any(path.is_file() and path.read_bytes() == raw for path in (root / "research" / "sources").rglob("*")),
            any(base64.b64decode(str(item["content_base64"])) == raw for item in files),
        )

    def restore(client: HttpTestClient, snapshot: Mapping[str, object]) -> None:
        response = client.post(
            "/api/data/restore",
            files={"file": ("library.json", json.dumps(snapshot).encode(), "application/json")},
        )
        assert response.status_code == 200, response.text

    # 1. A same-byte re-upload under a frozen clock still gets a new token; Delete needs the current one.
    with monkeypatch.context() as mp:
        root = tmp_path / "tokens"
        _data, kb, client = owner(root, mp)
        mp.setattr(research_module, "_utc_now", lambda: "2026-12-14T00:00:00.000000+00:00")
        raw = b"Daily routine."
        doc_id = int(kb.ingest_bytes(raw, "notes.txt", "text/plain")["document_id"])
        first = document(client, doc_id)
        kb.ingest_bytes(raw, "notes.txt", "text/plain", force=True)
        second = document(client, doc_id)
        assert second["ingested_at"] == first["ingested_at"]
        assert second["edit_token"] != first["edit_token"]
        anchor = str(cast(list[dict[str, object]], second["blocks"])[0]["anchor"])
        assert client.patch(
            f"/api/research/{doc_id}/blocks/{anchor}",
            json={"text": "Stale correction.", "expected_text": "Daily routine.",
                  "expected_document_token": first["edit_token"]},
        ).status_code == 409
        assert client.delete(
            f"/api/research/{doc_id}", params={"expected_document_token": first["edit_token"]}
        ).status_code == 409
        assert client.delete(f"/api/research/{doc_id}").status_code == 409
        assert kept(client, root, raw) == (True, True)
        assert client.delete(f"/api/research/{doc_id + 1}").status_code == 404
        assert client.delete(
            f"/api/research/{doc_id + 1}", params={"expected_document_token": second["edit_token"]}
        ).status_code == 404
        done = client.delete(f"/api/research/{doc_id}", params={"expected_document_token": second["edit_token"]})
        assert done.status_code == 200
        assert done.json() == {"deleted": doc_id}
        assert client.get(f"/api/research/{doc_id}").status_code == 404
        assert kept(client, root, raw) == (False, False)

    # 2. Two real edits before export keep the first generated text through upgrade and restore,
    #    so a successor that reveals a paragraph before or after the correction places both in order.
    def show_hidden(_node: object) -> bool:
        return False

    for position in ("before", "after"):
        breakfast, evening = "<p hidden>Breakfast.</p>", "<p>Evening routine.</p>"
        raw = ("<p>Daily routine.</p>" + (breakfast + evening if position == "before" else evening + breakfast)).encode()
        for mode in ("upgrade", "restore"):
            with monkeypatch.context() as mp:
                root = tmp_path / f"provenance-{position}-{mode}"
                _data, kb, client = owner(root, mp)
                doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
                detail = document(client, doc_id)
                assert [text for _, text in rows_of(client, doc_id)] == ["Daily routine.", "Evening routine."]
                path = f"/api/research/{doc_id}/blocks/{rows_of(client, doc_id)[1][0]}"
                for before, after in (("Evening routine.", "Call Sam."), ("Call Sam.", "Call Pat.")):
                    edited = client.patch(path, json={
                        "text": after, "expected_text": before, "expected_document_token": detail["edit_token"],
                    })
                    assert edited.status_code == 200, edited.text
                if mode == "restore":
                    snapshot = cast(dict[str, object], client.get("/api/data/export").json())
                    _dst, _dst_kb, client = owner(tmp_path / f"provenance-{position}-{mode}-dst", mp)
                    restore(client, snapshot)
                mp.setattr(research_ingest, "HTML_BLOCK_PRODUCER_VERSION", producer + 1)
                mp.setattr(research_ingest, "_is_hidden", show_hidden)
                want = ["Daily routine.", "Breakfast.", "Call Pat."]
                if position == "after":
                    want = ["Daily routine.", "Call Pat.", "Breakfast."]
                assert [text for _, text in rows_of(client, doc_id)] == want, (position, mode)
                exported_rows = cast(
                    list[dict[str, object]], client.get("/api/data/export").json()["tables"]["research_blocks"]
                )
                assert [row["generated_text"] for row in exported_rows if row["text"] == "Call Pat."] == [
                    "Evening routine."
                ], (position, mode)

    # 3. Release-base corrections recover the text they replaced when the frozen release-base
    #    extractor reproduces every other stored paragraph; otherwise nothing is overwritten.
    def seed(
        data: DataSovereignty, kb: ResearchKB, raw: bytes, rows: Sequence[tuple[str, bool]], made_by: int | None
    ) -> int:
        doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO research_blocks (doc_id, anchor, text, extraction_method, edited_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (doc_id, f"section-document-block-{i}", body, "owner_edit" if edited else "digital",
                     "2026-12-13T00:00:00Z" if edited else None)
                    for i, (body, edited) in enumerate(rows, 1)
                ],
            )
            conn.execute(
                "UPDATE research_documents SET blocks_extractor_version = ?, retired_anchors_json = NULL WHERE id = ?",
                (made_by, doc_id),
            )
            if made_by is None:
                conn.execute("DELETE FROM research_original_text WHERE doc_id = ?", (doc_id,))
            else:
                conn.execute(
                    "UPDATE research_original_text SET extractor_version = ? WHERE doc_id = ?", (made_by, doc_id)
                )
        return doc_id

    def legacy_snapshot(
        data: DataSovereignty, doc_id: int, rows: Sequence[tuple[str, bool]], made_by: int | None
    ) -> dict[str, object]:
        snapshot = data.export_snapshot()
        tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
        tables["research_blocks"] = [
            {
                "id": i, "doc_id": doc_id, "anchor": f"section-document-block-{i}", "page": None, "heading": None,
                "text": body, "extraction_method": "owner_edit" if edited else "digital", "confidence": 1.0,
                "needs_review": 0, "bbox_json": None, "edited_at": "2026-12-13T00:00:00Z" if edited else None,
            }
            for i, (body, edited) in enumerate(rows, 1)
        ]
        for row in tables["research_documents"]:
            for column in ("blocks_extractor_version", "retired_anchors_json", "document_incarnation"):
                row.pop(column, None)
        if made_by is None:
            for key in ("research_original_texts", "research_original_text_versions", "research_original_texts_version"):
                snapshot.pop(key, None)
        else:
            snapshot["research_original_text_versions"] = {str(doc_id): made_by}
            snapshot["research_original_texts_version"] = made_by
        return snapshot

    release_raw = b"<p>Monday plan.</p><div>Breakfast.</div><p>Evening routine.</p><p>Weekend plan.</p>"
    inserted = (
        ("before", b"<p>Monday plan.</p><p>Breakfast.</p><p>Evening routine.</p><p>Weekend plan.</p>",
         ["Monday plan.", "Breakfast.", "Evening routine.", call, "Weekend plan."]),
        ("after", b"<p>Monday plan.</p><p>Evening routine.</p><p>Breakfast.</p><p>Weekend plan.</p>",
         ["Monday plan.", "Evening routine.", "Breakfast.", call, "Weekend plan."]),
    )
    # R25 P1 #1: the release-base paragraph is now hidden and an unrelated new paragraph fills the same gap.
    substitution_raw = b"<p>Monday plan.</p><p hidden>Evening routine.</p><div>Breakfast at eight.</div><p>Weekend plan.</p>"
    scenarios: tuple[tuple[str, bytes, list[tuple[str, bool]], int | None, list[str], bool, bool], ...] = (
        ("release-base", release_raw, [("Monday plan.", False), (call, True), ("Weekend plan.", False)], None,
         ["Monday plan.", "Breakfast.", call, "Weekend plan."], True, False),
        ("release-base-mismatch", release_raw, [("Monday old plan.", False), (call, True), ("Weekend plan.", False)],
         None, ["Monday plan.", "Breakfast.", "Evening routine.", call, "Weekend plan."], False, True),
        ("release-base-substitution", substitution_raw,
         [("Monday plan.", False), (call, True), ("Weekend plan.", False)], None,
         ["Monday plan.", "Breakfast at eight.", call, "Weekend plan."], True, True),
        *(
            (f"r23-{label}", source, [("Monday plan.", False), (call, True), ("Weekend plan.", False)], 10, want,
             False, True)
            for label, source, want in inserted
        ),
    )
    for name, raw, rows, made_by, want, recovered, retired in scenarios:
        for mode in ("upgrade", "restore"):
            with monkeypatch.context() as mp:
                root = tmp_path / f"placement-{name}-{mode}"
                data, kb, client = owner(root, mp)
                doc_id = seed(data, kb, raw, rows, made_by)
                if mode == "restore":
                    snapshot = legacy_snapshot(data, doc_id, rows, made_by)
                    data, _dst_kb, client = owner(tmp_path / f"placement-{name}-{mode}-dst", mp)
                    restore(client, snapshot)
                result = rows_of(client, doc_id)
                assert [text for _, text in result] == want, (name, mode, result)
                assert [text for _, text in result].count(call) == 1
                with data.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                    generated = conn.execute(
                        "SELECT generated_text FROM research_blocks WHERE doc_id = ? AND text = ?", (doc_id, call)
                    ).fetchone()[0]
                assert generated == ("Evening routine." if recovered else None), (name, mode)
                if retired:
                    assert all(
                        anchor != "section-document-block-2" for anchor, text in result if text == call
                    ), (name, mode)
                    token = str(document(client, doc_id)["edit_token"])
                    assert client.patch(
                        f"/api/research/{doc_id}/blocks/section-document-block-2",
                        json={"text": "Wrong paragraph.", "expected_text": call, "expected_document_token": token},
                    ).status_code == 404, (name, mode)

    # 4. Placing corrections in an unequal gap is linear: twice the corrections costs about twice the work.
    target = research_module.__file__

    def traced_document(kb: ResearchKB, doc_id: int) -> tuple[int, dict[str, object] | None]:
        lines = [0]

        def count(frame: FrameType, event: str, arg: object) -> TraceFunction | None:
            del frame, arg
            if event == "line":
                lines[0] += 1
            return count

        def trace(frame: FrameType, event: str, arg: object) -> TraceFunction | None:
            del event, arg
            return count if frame.f_code.co_filename == target else None

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            found = kb.document(doc_id)
        finally:
            sys.settrace(previous)
        return lines[0], found

    with monkeypatch.context() as mp:
        data, kb, _client = owner(tmp_path / "linear", mp)
        work: list[int] = []
        for size in (600, 1200):
            raw = b"".join(b"<p>Current entry %d.</p>" % i for i in range(size + 1))
            doc_id = int(kb.ingest_bytes(raw, f"notes-{size}.html", "text/html")["document_id"])
            with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
                conn.execute("DELETE FROM research_blocks WHERE doc_id = ?", (doc_id,))
                conn.executemany(
                    "INSERT INTO research_blocks (doc_id, anchor, text, extraction_method, edited_at)"
                    " VALUES (?, ?, ?, 'owner_edit', '2026-12-13T00:00:00Z')",
                    [(doc_id, f"section-document-block-{i + 1}", f"Saved correction {i}.") for i in range(size)],
                )
                conn.execute(
                    "UPDATE research_documents SET blocks_extractor_version = ? WHERE id = ?", (producer - 1, doc_id)
                )
            lines, detail = traced_document(kb, doc_id)
            work.append(lines)
            assert detail is not None
            texts = [str(row["text"]) for row in cast(list[dict[str, object]], detail["blocks"])]
            assert [text for text in texts if text.startswith("Current entry")] == [
                f"Current entry {i}." for i in range(size + 1)
            ]
            assert [text for text in texts if text.startswith("Saved correction")] == [
                f"Saved correction {i}." for i in range(size)
            ]
        assert work[1] <= 2.5 * work[0], work

    # 5. An empty erasure text stays authoritative through a fileless export and restore,
    #    and stays distinct from a document that never had one.
    with monkeypatch.context() as mp:
        root = tmp_path / "fileless"
        data, kb, _client = owner(root, mp)
        empty_id = int(kb.ingest_bytes(b"<p>Garden worksheet</p>", "garden.html", "text/html")["document_id"])
        missing_id = int(kb.ingest_bytes(b"<p>Sorrel notes</p>", "sorrel.html", "text/html")["document_id"])
        with data.store._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            paths = [
                str(conn.execute("SELECT artifact_path FROM research_documents WHERE id = ?", (doc,)).fetchone()[0])
                for doc in (empty_id, missing_id)
            ]
            conn.execute("UPDATE research_documents SET artifact_path = NULL WHERE id IN (?, ?)", (empty_id, missing_id))
            conn.execute("UPDATE research_original_text SET text = '' WHERE doc_id = ?", (empty_id,))
            conn.execute("DELETE FROM research_original_text WHERE doc_id = ?", (missing_id,))
        for rel in paths:
            (root / rel).unlink()
        snapshot = data.export_snapshot()
        assert snapshot["research_original_texts"] == {str(empty_id): ""}
        assert snapshot["research_original_text_versions"] == {str(empty_id): research_ingest.ERASURE_TEXT_VERSION}
        assert not any(item.get("path") in paths for item in cast(list[dict[str, object]], snapshot["files"]))
        dst, _dst_kb, _dst_client = owner(tmp_path / "fileless-dst", mp)
        dst.restore_snapshot(snapshot)
        with dst.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            assert tuple(conn.execute(
                "SELECT text, extractor_version FROM research_original_text WHERE doc_id = ?", (empty_id,)
            ).fetchone()) == ("", research_ingest.ERASURE_TEXT_VERSION)
            assert conn.execute(
                "SELECT 1 FROM research_original_text WHERE doc_id = ?", (missing_id,)
            ).fetchone() is None


def test_r25_accent_distinguished_people_never_confirm_each_other(tmp_path: Path) -> None:
    import unicodedata

    from therapy.dialogue import text_turn
    from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply

    frames = (
        ("en", "It sounds like ", "{0} teaches {1} French", "French", "Is that right?", "Yes"),
        ("es", "Parece que ", "{0} enseña francés a {1}", "francés", "¿Es correcto?", "Sí"),
        ("pt", "Parece que ", "{0} ensina francês a {1}", "francês", "Entendi direito?", "Sim"),
    )
    pairs = (("alex peña", "alex pena"), ("A. Peña", "A. Pena"), ("Dr. Peña", "Dr. Pena"), ("Alex Hòa", "Alex Hóa"))

    # 1. Delivery: lower-case, initialed and titled names, NFC or NFD, aligned or reversed.
    for form in ("NFC", "NFD"):
        for _language, frame, pattern, _topic, question, _yes in frames:
            for raw_one, raw_two in pairs:
                one = unicodedata.normalize(form, raw_one)
                two = unicodedata.normalize(form, raw_two)
                claim = pattern.format(one, two)
                for reflection in (
                    f"{frame}{claim}. {question}",
                    f"I have noticed this across 3 conversations: {claim} Does that feel accurate to you?",
                ):
                    insight: DeliveredInsight = {
                        "insight_id": "one", "delivery_token": "delivery", "claim_kind": "node",
                        "claim_id": 1, "reflection": reflection,
                    }
                    assert reflection_surfaced_in_reply(f"{frame}{claim}. {question}", insight), (form, reflection)
                    for wrong in (pattern.format(two, one), pattern.format(one, one)):
                        assert not reflection_surfaced_in_reply(f"{frame}{wrong}. {question}", insight), (form, wrong)
    for spoken, written in (("José teaches Sam French", "Jose"), ("josé teaches Sam French", "jose")):
        drift: DeliveredInsight = {
            "insight_id": "one", "delivery_token": "delivery", "claim_kind": "node", "claim_id": 1,
            "reflection": f"I have noticed this across 3 conversations: {spoken} Does that feel accurate to you?",
        }
        assert reflection_surfaced_in_reply(f"It sounds like {written} teaches Sam French. Is that right?", drift)

    # 2. Conversations, including a receipt an earlier build recorded for a reversed reply.
    def conversation(
        root: Path, claim: str, topic: str, reply_text: str, language: str, yes: str, *, receipt: bool
    ) -> tuple[str, str]:
        root.mkdir(parents=True, exist_ok=True)
        person = DataSovereignty(root)
        session = person.store.create_session()
        node_id: int | None = None
        for origin in ("first", "first", "second"):
            node_id = person.model.upsert_node("pattern", claim, session_id=origin)
        assert node_id is not None
        assert person.model.propose(node_id)
        queue = InsightService(person.model)
        context = ContextAssembler(person.model, person.store, embedder=SemanticTestEmbedder(), insight_service=queue)

        class Responder:
            async def respond(self, text: str, context: TurnContext, **_kw: object) -> str:
                if text == topic:
                    assert context["insight"]
                    return reply_text
                return "Okay."

        service = TextTurnService(store=person.store, model=person.model, context=context, responder=Responder())

        def surfaced(*_args: object, **_kwargs: object) -> bool:
            return True

        snooze_cmd = {"en": "Not now", "es": "Ahora no", "pt": "Agora não"}.get(language, "Not now")

        async def talk() -> None:
            if receipt:
                with patch.object(text_turn, "reflection_surfaced_in_reply", surfaced):
                    await service.turn(topic, language, session_id=session)
            else:
                await service.turn(topic, language, session_id=session)
            await service.turn(snooze_cmd, language, session_id=session)

        asyncio.run(talk())
        node = person.model.get_node(node_id)
        assert node is not None
        return str(queue.list()[0]["state"]), str(node["status"])

    for index, (language, frame, pattern, topic, question, yes) in enumerate(frames):
        for pair_index, (one, two) in enumerate(pairs[:3]):
            claim = pattern.format(one, two)
            aligned = f"{frame}{claim}. {question}"
            reversed_reply = f"{frame}{pattern.format(two, one)}. {question}"
            base = tmp_path / f"r25-names-{index}-{pair_index}"
            assert conversation(base / "aligned", claim, topic, aligned, language, yes, receipt=False) == (
                "snoozed", "proposed"
            ), (language, one)
            assert conversation(base / "reversed", claim, topic, reversed_reply, language, yes, receipt=False) == (
                "queued", "proposed"
            ), (language, one)
            outstanding = conversation(base / "receipt", claim, topic, reversed_reply, language, yes, receipt=True)
            assert outstanding == ("shown", "proposed"), (language, one, outstanding)
            assert conversation(base / "receipt-aligned", claim, topic, aligned, language, yes, receipt=True) == (
                "snoozed", "proposed"
            ), (language, one)


def _r26_owner(
    root: Path, mp: pytest.MonkeyPatch, *, raise_server_exceptions: bool = True
) -> tuple[ResearchKB, HttpTestClient]:
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.server import app as server_app

    root.mkdir(parents=True, exist_ok=True)
    mp.setenv("THERAPY_DATA_DIR", str(root))
    _reset_app_singletons()
    data = DataSovereignty(root)
    kb = ResearchKB(root, embedder=SemanticEmbedder())
    mp.setattr(server_app, "_model", lambda: data.model)
    mp.setattr(server_app, "_research", lambda: kb)
    return kb, cast(HttpTestClient, TestClient(server_app.app, raise_server_exceptions=raise_server_exceptions))


def _r26_exports(client: HttpTestClient, kb: ResearchKB, raw: bytes) -> tuple[bool, bool]:
    """Whether the account export and the library export still carry these exact bytes."""
    import base64

    files = cast(list[dict[str, object]], client.get("/api/data/export").json()["files"])
    documents = cast(list[dict[str, object]], kb.export_all()["documents"])
    return (
        any(base64.b64decode(str(item["content_base64"])) == raw for item in files),
        any(
            document["artifact_base64"] is not None and base64.b64decode(str(document["artifact_base64"])) == raw
            for document in documents
        ),
    )


def _r26_erase(client: HttpTestClient, pattern: str) -> tuple[int, int]:
    rule = {"kind": "never_store", "value": pattern}
    preview = cast(dict[str, object], client.post("/api/graph/boundaries/preview", json=rule).json()["preview"])
    response = client.post(
        "/api/graph/boundaries",
        json={
            **rule,
            "expected_total": preview["total"],
            "expected_research_documents": preview["research_documents"],
            "expected_approval_token": preview["approval_token"],
        },
    )
    assert response.status_code == 200, response.text
    removed = int(cast(dict[str, int], response.json()["removed"])["research_documents_removed"])
    return int(cast(int, preview["research_documents"])), removed


def test_r26_link_metadata_is_never_text_and_readable_aria_text_always_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R25 P1 #2 and #3: a rule erases an HTML original for words a reader can meet, never for a link."""
    from therapy.knowledge import research_ingest

    links = (
        ("og-url", '<meta property="og:url" content="https://example.org/topics/Cobalt/">'),
        ("og-image", '<meta property="og:image" content="https://example.org/Cobalt.png">'),
        ("twitter-image", '<meta name="twitter:image" content="https://example.org/Cobalt.png">'),
        ("json-ld-relative-url", '<script type="application/ld+json">'
         '{"@context":"https://schema.org","@type":"WebPage","url":"/Cobalt/"}</script>'),
        ("json-ld-mailto-url", '<script type="application/ld+json">'
         '{"@context":"https://schema.org","@type":"WebPage","url":"mailto:Cobalt@example.org"}</script>'),
    )
    readable = (
        ("og-title", '<meta property="og:title" content="Cobalt">'),
        ("og-image-alt", '<meta property="og:image:alt" content="Cobalt">'),
        ("twitter-image-alt", '<meta name="twitter:image:alt" content="Cobalt">'),
        ("json-ld-description", '<script type="application/ld+json">{"@type":"WebPage","description":"Cobalt"}</script>'),
        ("json-ld-headline", '<script type="application/ld+json">{"@type":"Article","headline":"Cobalt"}</script>'),
    )
    body_only = (
        ("og-image-secure-url", '<meta property="og:image:secure_url" content="https://example.org/Cobalt.png">', False),
        ("twitter-image-src", '<meta name="twitter:image:src" content="https://example.org/Cobalt.png">', False),
        ("json-ld-email", '<script type="application/ld+json">{"@type":"Person","email":"Cobalt@example.org"}</script>',
         False),
        ("json-ld-relative-same-as", '<script type="application/ld+json">{"sameAs":["../Cobalt"]}</script>', False),
        ("json-ld-mailto-any-key", '<script type="application/ld+json">{"contact":"mailto:Cobalt@example.org"}</script>',
         False),
        ("json-ld-image-caption", '<script type="application/ld+json">'
         '{"image":{"@type":"ImageObject","url":"/garden.png","caption":"Cobalt"}}</script>', True),
        ("json-ld-hashtag-keyword", '<script type="application/ld+json">{"keywords":"#Cobalt"}</script>', True),
        ("aria-placeholder", '<div contenteditable="true" role="textbox" aria-placeholder="Cobalt">Garden.</div>', True),
        ("aria-roledescription", '<article aria-roledescription="Cobalt">Garden</article>', True),
        ("aria-braillelabel", '<button aria-label="Next" aria-braillelabel="Cobalt">Next</button>', True),
        ("aria-brailleroledescription",
         '<article aria-roledescription="Card" aria-brailleroledescription="Cobalt">Garden</article>', True),
        ("aria-id-references",
         '<button aria-labelledby="Cobalt" aria-describedby="Cobalt" aria-controls="Cobalt" aria-owns="Cobalt"'
         ' aria-details="Cobalt" aria-errormessage="Cobalt" aria-flowto="Cobalt" aria-activedescendant="Cobalt">'
         'Details</button><p id="Cobalt">Garden.</p>', False),
    )
    cases: list[tuple[str, bytes, bool]] = [
        (label, ("<!doctype html><main>Garden worksheet.</main>" + fragment).encode(), erased)
        for label, fragment, erased in body_only
    ]
    for erased, fragments in ((False, links), (True, readable)):
        for label, fragment in fragments:
            cases.append((f"body-{label}", ("<!doctype html><main>Garden worksheet.</main>" + fragment).encode(), erased))
            cases.append((
                f"head-{label}",
                ('<!doctype html><html lang="en"><head><title>Garden</title>' + fragment
                 + "</head><body><p>Garden worksheet.</p></body></html>").encode(),
                erased,
            ))
    for label, raw, erased in cases:
        with monkeypatch.context() as mp:
            root = tmp_path / label
            kb, client = _r26_owner(root, mp)
            upload = client.post("/api/research/ingest", files={"file": ("notes.html", raw, "text/html")})
            assert upload.status_code == 200, (label, upload.text)
            assert _r26_exports(client, kb, raw) == (True, True), label
            counts = _r26_erase(client, "Cobalt")
            on_disk = any(path.is_file() and path.read_bytes() == raw for path in root.rglob("*"))
            want = (1, 1, False, False, False) if erased else (0, 0, True, True, True)
            assert (*counts, on_disk, *_r26_exports(client, kb, raw)) == want, label

    # Erasure text cached by R25 (version 13) still holds the link, so it is read again.
    with monkeypatch.context() as mp:
        root = tmp_path / "r25-cache"
        kb, client = _r26_owner(root, mp)
        raw = b'<!doctype html><main>Garden worksheet.</main><meta property="og:url" content="https://example.org/Cobalt/">'
        doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
        r25_text = research_ingest.SEARCHABLE_PROFILE_SEPARATOR.join(
            ["Garden worksheet.", "https://example.org/Cobalt/"]
        )
        with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute(
                "UPDATE research_original_text SET text = ?, extractor_version = 13 WHERE doc_id = ?",
                (r25_text, doc_id),
            )
        assert _r26_erase(client, "Cobalt") == (0, 0)
        assert _r26_exports(client, kb, raw) == (True, True)


def test_r26_restored_originals_leave_no_copy_after_erasure_or_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R25 P1 #4: a restore removes the originals it replaces, so erasure and Delete leave no copy on disk."""
    import json

    raw = b"<p>Garden worksheet.</p><p hidden>Cobalt.</p>"

    def holders(root: Path, content: bytes) -> list[str]:
        return sorted(
            str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and content in path.read_bytes()
        )

    def restore(client: HttpTestClient, snapshot: object) -> None:
        response = client.post(
            "/api/data/restore",
            files={"file": ("backup.json", json.dumps(snapshot).encode(), "application/json")},
        )
        assert response.status_code == 200, response.text

    def restore_dirs(root: Path) -> list[str]:
        return [path.name for path in (root / "research" / "sources").iterdir() if path.name.startswith(".restore-")]

    for ending in ("erase", "delete"):
        for restores in (1, 2):
            with monkeypatch.context() as mp:
                root = tmp_path / f"{ending}-{restores}"
                kb, client = _r26_owner(root, mp)
                upload = client.post("/api/research/ingest", files={"file": ("notes.html", raw, "text/html")})
                assert upload.status_code == 200, upload.text
                doc_id = int(upload.json()["document"]["id"])
                snapshot = client.get("/api/data/export").json()
                for _ in range(restores):
                    restore(client, snapshot)
                assert len(holders(root, raw)) == 1, (ending, restores, holders(root, raw))
                assert len(restore_dirs(root)) == 1, (ending, restores, restore_dirs(root))
                assert _r26_exports(client, kb, raw) == (True, True)
                if ending == "erase":
                    assert _r26_erase(client, "Cobalt") == (1, 1), (ending, restores)
                else:
                    token = client.get(f"/api/research/{doc_id}").json()["document"]["edit_token"]
                    deleted = client.delete(f"/api/research/{doc_id}", params={"expected_document_token": token})
                    assert deleted.status_code == 200, deleted.text
                assert client.get(f"/api/research/{doc_id}").status_code == 404
                assert holders(root, raw) == [], (ending, restores)
                assert restore_dirs(root) == [], (ending, restores)
                assert _r26_exports(client, kb, raw) == (False, False), (ending, restores)

    # A restore that puts another original under the same ID removes the one it replaced.
    with monkeypatch.context() as mp:
        other = tmp_path / "december-installation"
        december = b"<p>December notes.</p>"
        _other_kb, other_client = _r26_owner(other, mp)
        assert other_client.post(
            "/api/research/ingest", files={"file": ("december.html", december, "text/html")}
        ).status_code == 200
        replacement = other_client.get("/api/data/export").json()
    with monkeypatch.context() as mp:
        root = tmp_path / "replaced"
        kb, client = _r26_owner(root, mp)
        upload = client.post("/api/research/ingest", files={"file": ("notes.html", raw, "text/html")})
        assert upload.status_code == 200, upload.text
        restore(client, replacement)
        assert [str(row["filename"]) for row in kb.documents()] == ["december.html"]
        assert holders(root, raw) == []
        assert len(holders(root, december)) == 1
        assert _r26_exports(client, kb, raw) == (False, False)


def test_r27_a_whole_link_is_never_text_and_a_sentence_that_starts_with_one_always_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R26 P1 #1 and #2: what a property means, not how it is spelled, decides whether its value is a link."""
    import json

    def graph(fields: dict[str, object]) -> str:
        document = {"@context": "https://schema.org", "@type": "Article", **fields}
        return '<script type="application/ld+json">' + json.dumps(document) + "</script>"

    def tagged(text: str) -> dict[str, str]:
        return {"@value": text, "@language": "en"}

    def page(fragment: str) -> bytes:
        return ("<!doctype html><html><head>" + fragment + "</head><body><p>Garden worksheet.</p></body></html>").encode()

    # Each link has a readable control on the same property family.
    cases: tuple[tuple[str, str, bool], ...] = (
        ("expanded-image", graph({"https://schema.org/image": "photos/Cobalt.jpg"}), False),
        ("compact-iri-image", graph({"schema:image": "photos/Cobalt.jpg"}), False),
        ("expanded-image-caption", graph({"https://schema.org/image": {"https://schema.org/caption": "Cobalt"}}), True),
        ("gallery-image", '<meta name="twitter:image0" content="https://example.org/photos/Cobalt.jpg">', False),
        ("gallery-third-image", '<meta name="twitter:image2" content="https://example.org/photos/Cobalt.jpg">', False),
        ("gallery-image-alt", '<meta name="twitter:image0:alt" content="Cobalt">', True),
        ("irc-citation", graph({"citation": "irc://irc.example.org/Cobalt"}), False),
        ("doi-citation", graph({"citation": "doi:10.1000/Cobalt"}), False),
        ("relative-citation", graph({"citation": "notes/Cobalt.html"}), False),
        ("expanded-relative-citation", graph({"http://schema.org/citation": "docs/Cobalt.pdf"}), False),
        ("prose-citation", graph({"citation": "Rivera, The Cobalt worksheet, 2024"}), True),
        ("one-word-citation", graph({"citation": "Cobalt"}), True),
        ("labelled-keyword", graph({"keywords": ["Cobalt:1"]}), True),
        ("labelled-identifier", graph({"identifier": "Cobalt:1"}), True),
        ("link-only-description", graph({"description": "https://example.org/Cobalt/"}), False),
        ("irc-only-description", graph({"description": "irc://irc.example.org/Cobalt"}), False),
        ("doi-only-description", graph({"description": "doi:10.1000/Cobalt"}), False),
        ("sentence-starting-with-link",
         graph({"description": "https://example.org is the reference for the Cobalt worksheet."}), True),
        ("sentence-ending-with-link", graph({"description": "The Cobalt worksheet reference is https://example.org"}), True),
        ("expanded-description", graph({"https://schema.org/description": "#Cobalt"}), True),
        ("plain-keyword", graph({"keywords": ["#Cobalt", "#Garden"]}), True),
        ("language-tagged-keyword", graph({"keywords": [tagged("#Cobalt")]}), True),
        ("listed-keyword", graph({"keywords": {"@list": ["#Cobalt"]}}), True),
        ("plain-caption", graph({"image": {"caption": "Cobalt"}}), True),
        ("language-tagged-caption", graph({"image": {"caption": tagged("#Cobalt")}}), True),
        ("language-tagged-image-url", graph({"image": {"url": tagged("photos/Cobalt.jpg")}}), False),
    )
    for label, fragment, erased in cases:
        with monkeypatch.context() as mp:
            root = tmp_path / label
            kb, client = _r26_owner(root, mp)
            raw = page(fragment)
            upload = client.post("/api/research/ingest", files={"file": ("garden.html", raw, "text/html")})
            assert upload.status_code == 200, (label, upload.text)
            assert _r26_exports(client, kb, raw) == (True, True), label
            counts = _r26_erase(client, "Cobalt")
            on_disk = any(path.is_file() and path.read_bytes() == raw for path in root.rglob("*"))
            want = (1, 1, False, False, False) if erased else (0, 0, True, True, True)
            assert (*counts, on_disk, *_r26_exports(client, kb, raw)) == want, label

    # Erasure text cached by R26 (version 14) classified these by spelling, so it is read again.
    from therapy.knowledge import research_ingest

    cached_by_r26 = (
        ("r26-expanded-image", graph({"https://schema.org/image": "photos/Cobalt.jpg"}),
         ["photos/Cobalt.jpg", "Garden worksheet."], False),
        ("r26-sentence-starting-with-link",
         graph({"description": "https://example.org is the reference for the Cobalt worksheet."}),
         ["Garden worksheet."], True),
    )
    for label, fragment, units, erased in cached_by_r26:
        with monkeypatch.context() as mp:
            root = tmp_path / label
            kb, client = _r26_owner(root, mp)
            raw = page(fragment)
            doc_id = int(kb.ingest_bytes(raw, "garden.html", "text/html")["document_id"])
            with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
                conn.execute(
                    "UPDATE research_original_text SET text = ?, extractor_version = 14 WHERE doc_id = ?",
                    (research_ingest.SEARCHABLE_PROFILE_SEPARATOR.join(units), doc_id),
                )
            assert _r26_erase(client, "Cobalt") == ((1, 1) if erased else (0, 0)), label
            assert _r26_exports(client, kb, raw) == (not erased, not erased), label


def test_r27_an_empty_delete_token_is_stale_not_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R26 supplemental: `?expected_document_token=` matches no document, so 409, or 404 without one."""
    kb, client = _r26_owner(tmp_path / "owner", monkeypatch)
    raw = b"<p>Garden worksheet.</p>"
    doc_id = int(kb.ingest_bytes(raw, "notes.html", "text/html")["document_id"])
    empty = {"expected_document_token": ""}
    assert client.delete(f"/api/research/{doc_id}", params=empty).status_code == 409
    assert client.delete(f"/api/research/{doc_id + 1}", params=empty).status_code == 404
    assert _r26_exports(client, kb, raw) == (True, True)


_R27_INTERRUPTED_RESTORE = """
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from therapy import data

service = data.DataSovereignty(Path(sys.argv[1]))
original = data._sovereignty_stage


@contextmanager
def ends_the_process(operation, stage):
    with original(operation, stage) as span:
        if operation == "restore" and stage == "activate" and sys.argv[3] == "before-commit":
            os._exit(77)
        yield span
    if operation == "restore" and stage == "activate":
        os._exit(77)


data._sovereignty_stage = ends_the_process
service.restore_snapshot(json.loads(Path(sys.argv[2]).read_bytes()))
"""


def test_r27_no_original_survives_delete_or_erasure_after_an_interrupted_or_earlier_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R26 P1 #3, #4, #5 and P3 #9: copies an interrupted restore or an earlier build left go too.

    The interrupted restore runs in a child process that ends just before or just after its commit,
    as a crash would. Each case restarts, optionally restores again, then deletes or erases.
    """
    import hashlib
    import subprocess
    import sys

    raw = b"<p>Garden worksheet.</p><p hidden>Cobalt.</p>"

    def holders(root: Path) -> list[str]:
        return sorted(
            str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and raw in path.read_bytes()
        )

    def restore_dirs(root: Path) -> list[str]:
        return sorted(path.name for path in (root / "research" / "sources").glob(".restore-*"))

    def queued(kb: ResearchKB) -> list[str]:
        with kb._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            if conn.execute(
                "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'pending_research_unlinks'"
            ).fetchone() is None:
                return []
            return [str(row[0]) for row in conn.execute("SELECT path FROM pending_research_unlinks")]

    cases = (
        ("before-commit", True, "delete"),
        ("before-commit", True, "erase"),
        ("before-commit", False, "delete"),
        ("before-commit", False, "erase"),
        ("after-commit", False, "delete"),
        ("after-commit", False, "erase"),
        ("earlier-build", True, "delete"),
        ("earlier-build", True, "erase"),
        ("earlier-build", False, "delete"),
        ("earlier-build", False, "erase"),
    )
    for leftover, restores, ending in cases:
        label = f"{leftover}-{'restore-' if restores else ''}{ending}"
        with monkeypatch.context() as mp:
            root = tmp_path / label
            _kb, client = _r26_owner(root, mp)
            upload = client.post("/api/research/ingest", files={"file": ("notes.html", raw, "text/html")})
            assert upload.status_code == 200, upload.text
            doc_id = int(upload.json()["document"]["id"])
            backup = client.get("/api/data/export").content
            if leftover == "earlier-build":
                # The release base named an original by its digest; R25 added a suffix. Both
                # builds' restores kept the upload they replaced.
                digest = hashlib.sha256(raw).hexdigest()
                for name in (f"{digest}.html", f"{digest}-abdada55f061.html"):
                    (root / "research" / "sources" / name).write_bytes(raw)
            else:
                archive = tmp_path / f"{label}.json"
                archive.write_bytes(backup)
                ended = subprocess.run(
                    [sys.executable, "-c", _R27_INTERRUPTED_RESTORE, str(root), str(archive), leftover],
                    check=False,
                    timeout=120,
                )
                assert ended.returncode == 77, label
            assert len(holders(root)) == (3 if leftover == "earlier-build" else 2), (label, holders(root))
        with monkeypatch.context() as mp:
            kb, client = _r26_owner(root, mp)
            if leftover == "after-commit":
                assert len(queued(kb)) == 1, label
            if restores:
                response = client.post(
                    "/api/data/restore", files={"file": ("backup.json", backup, "application/json")}
                )
                assert response.status_code == 200, (label, response.text)
                assert (len(holders(root)), len(restore_dirs(root)), queued(kb)) == (1, 1, []), (label, holders(root))
            assert _r26_exports(client, kb, raw) == (True, True), label
            if ending == "erase":
                assert _r26_erase(client, "Cobalt") == (1, 1), label
            else:
                token = client.get(f"/api/research/{doc_id}").json()["document"]["edit_token"]
                deleted = client.delete(f"/api/research/{doc_id}", params={"expected_document_token": token})
                assert deleted.status_code == 200, (label, deleted.text)
            assert client.get(f"/api/research/{doc_id}").status_code == 404, label
            assert _r26_exports(client, kb, raw) == (False, False), label
            assert (holders(root), restore_dirs(root), queued(kb)) == ([], [], []), label


def test_r27_a_delete_during_a_restore_keeps_the_originals_it_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Delete from another tab while a restore writes its files never removes them."""
    import json

    from therapy import data as data_module

    first, second = b"<p>Garden worksheet.</p>", b"<p>Spring worksheet.</p>"
    kb, client = _r26_owner(tmp_path / "owner", monkeypatch)
    kb.ingest_bytes(first, "garden.html", "text/html")
    second_id = int(kb.ingest_bytes(second, "spring.html", "text/html")["document_id"])
    snapshot = client.get("/api/data/export").json()
    stage = data_module._sovereignty_stage  # pyright: ignore[reportPrivateUsage]
    deleted: list[bool] = []

    @contextmanager
    def deletes_after_staging(operation: data_module.SovereigntyOperation, name: str) -> Generator[object]:
        with stage(operation, name) as span:
            yield span
        if operation == "restore" and name == "stage_files" and not deleted:
            deleted.append(kb.delete_document(second_id))

    monkeypatch.setattr(data_module, "_sovereignty_stage", deletes_after_staging)
    restored = client.post(
        "/api/data/restore",
        files={"file": ("backup.json", json.dumps(snapshot).encode(), "application/json")},
    )
    assert restored.status_code == 200, restored.text
    assert deleted == [True]
    assert sorted(str(row["filename"]) for row in kb.documents()) == ["garden.html", "spring.html"]
    assert [_r26_exports(client, kb, raw) for raw in (first, second)] == [(True, True), (True, True)]


def test_r27_an_upload_in_flight_keeps_its_original_through_a_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Delete removes every unreferenced original, never the file of an upload not yet committed.

    Without file locks, as on a filesystem whose locks never conflict, the process still knows its
    own uploads.
    """
    import fcntl
    from types import SimpleNamespace

    from therapy import write_fence
    from therapy.knowledge import research

    kept, old, arriving = b"<p>Kept worksheet.</p>", b"<p>Old worksheet.</p>", b"<p>New worksheet.</p>"

    def never_held(descriptor: int, operation: int) -> None:
        return None

    def upload_while_deleting(point: str) -> None:
        with monkeypatch.context() as mp:
            root = tmp_path / point
            kb, client = _r26_owner(root, mp)
            kb.ingest_bytes(kept, "kept.html", "text/html")
            old_id = int(kb.ingest_bytes(old, "old.html", "text/html")["document_id"])
            deleted: list[bool] = []

            def delete_old() -> None:
                if not deleted:
                    deleted.append(kb.delete_document(old_id))

            if point == "before-rename-without-file-locks":
                mp.setattr(research, "fcntl", SimpleNamespace(
                    flock=never_held, LOCK_EX=fcntl.LOCK_EX, LOCK_SH=fcntl.LOCK_SH, LOCK_NB=fcntl.LOCK_NB
                ))
            if point.startswith("before-rename"):
                durable = write_fence.durable

                @contextmanager
                def deletes_first() -> Generator[None]:
                    [temporary] = kb.artifact_dir.glob("*.tmp")
                    delete_old()
                    assert temporary.is_file(), point
                    with durable():
                        yield

                mp.setattr(research, "write_fence", SimpleNamespace(durable=deletes_first))
            else:
                write = kb._write_artifact  # pyright: ignore[reportPrivateUsage]

                def deletes_after(digest: str, filename: str, data: bytes) -> Path:
                    path = write(digest, filename, data)
                    delete_old()
                    return path

                mp.setattr(kb, "_write_artifact", deletes_after)
            kb.ingest_bytes(arriving, "new.html", "text/html")
            assert deleted == [True], point
            on_disk = sorted(
                content
                for content in (path.read_bytes() for path in root.rglob("*") if path.is_file())
                if content in (kept, old, arriving)
            )
            assert on_disk == sorted([kept, arriving]), point
            assert [_r26_exports(client, kb, raw) for raw in (kept, old, arriving)] == [
                (True, True), (False, False), (True, True)
            ], point

    upload_while_deleting("before-rename")
    upload_while_deleting("before-rename-without-file-locks")
    upload_while_deleting("before-commit")


_R28_UPLOAD = """
import fcntl
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[2])
sys.path.insert(0, str(Path(sys.argv[2]) / "src"))
from tests.suites.integration.test_research import SemanticEmbedder
from therapy import write_fence
from therapy.knowledge import research

mode = sys.argv[3]
kb = research.ResearchKB(Path(sys.argv[1]), embedder=SemanticEmbedder())
if mode in ("before-lock", "ends-empty", "simultaneous"):
    original_flock = fcntl.flock

    def lock_boundary(fd: int, operation: int) -> None:
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        if operation != fcntl.LOCK_EX or path.parent != kb.artifact_dir or path.suffix != ".tmp":
            original_flock(fd, operation)
            return
        if mode == "ends-empty":
            os._exit(78)
        print("created", flush=True)
        sys.stdin.readline()
        original_flock(fd, operation)

    research.fcntl = SimpleNamespace(
        flock=lock_boundary,
        LOCK_EX=fcntl.LOCK_EX,
        LOCK_SH=fcntl.LOCK_SH,
        LOCK_NB=fcntl.LOCK_NB,
    )
else:
    @contextmanager
    def before_rename():
        if mode == "ends":
            os._exit(77)
        print("written", flush=True)
        sys.stdin.readline()
        with write_fence.durable():
            yield

    research.write_fence = SimpleNamespace(durable=before_rename)

raw = Path(sys.argv[4]).read_bytes()
if mode == "simultaneous":
    import pytest
    from tests.suites.integration.test_memory_wave1_contracts import _r26_owner

    with pytest.MonkeyPatch.context() as mp:
        _, client = _r26_owner(kb.data_dir, mp)
        result = client.post("/api/research/ingest", files={"file": ("garden.html", raw, "text/html")})
        print(result.status_code, flush=True)
else:
    kb.ingest_bytes(raw, "garden.html", "text/html")
"""


def test_r28_an_upload_whose_process_ended_leaves_no_copy_and_a_live_one_keeps_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R27 P1 #1: a process that ends after writing an upload's temporary, before renaming it, leaves
    a full copy. Delete, confirmed erasure and restore remove it; an upload still running in another
    process keeps its temporary through a Delete and completes.
    """
    import select
    import subprocess
    import sys

    repository = Path(__file__).resolve().parents[3]
    raw = b"<p>Garden worksheet.</p><p>Cobalt.</p>"
    lost = b"<p>Interrupted original.</p>"

    def holders(root: Path, payload: bytes = raw) -> list[str]:
        return sorted(
            path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() and payload in path.read_bytes()
        )

    def temporaries(root: Path) -> list[str]:
        return sorted(path.name for path in (root / "research" / "sources").glob("*.tmp"))

    def upload_in_child(root: Path, mode: str, payload: bytes = raw) -> subprocess.Popen[bytes]:
        source = root.parent / f"{root.name}-upload.html"
        source.write_bytes(payload)
        return subprocess.Popen(
            [sys.executable, "-c", _R28_UPLOAD, str(root), str(repository), mode, str(source)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    for ending in ("delete", "erase", "restore"):
        with monkeypatch.context() as mp:
            root = tmp_path / ending
            kb, client = _r26_owner(root, mp)
            with upload_in_child(root, "ends") as ended:
                assert ended.wait(timeout=120) == 77, ending
            [abandoned] = temporaries(root)
            assert holders(root) == [f"research/sources/{abandoned}"], ending
            upload = client.post("/api/research/ingest", files={"file": ("garden.html", raw, "text/html")})
            assert upload.status_code == 200, (ending, upload.text)
            doc_id = int(upload.json()["document"]["id"])
            assert len(holders(root)) == 2, (ending, holders(root))
            assert _r26_exports(client, kb, raw) == (True, True), ending
            if ending == "restore":
                backup = client.get("/api/data/export").content
                restored = client.post("/api/data/restore", files={"file": ("backup.json", backup, "application/json")})
                assert restored.status_code == 200, restored.text
                assert (len(holders(root)), temporaries(root)) == (1, []), holders(root)
                assert _r26_exports(client, kb, raw) == (True, True)
            if ending == "erase":
                assert _r26_erase(client, "Cobalt") == (1, 1)
            else:
                token = client.get(f"/api/research/{doc_id}").json()["document"]["edit_token"]
                deleted = client.delete(f"/api/research/{doc_id}", params={"expected_document_token": token})
                assert deleted.status_code == 200, (ending, deleted.text)
            assert client.get(f"/api/research/{doc_id}").status_code == 404, ending
            assert _r26_exports(client, kb, raw) == (False, False), ending
            assert (holders(root), temporaries(root)) == ([], []), ending

    with monkeypatch.context() as mp:
        root = tmp_path / "ends-empty"
        kb, client = _r26_owner(root, mp)
        old_id = int(kb.ingest_bytes(b"<p>Old worksheet.</p>", "old.html", "text/html")["document_id"])
        with upload_in_child(root, "ends-empty") as ended:
            assert ended.wait(timeout=120) == 78
        assert len(temporaries(root)) == 1
        token = client.get(f"/api/research/{old_id}").json()["document"]["edit_token"]
        deleted = client.delete(f"/api/research/{old_id}", params={"expected_document_token": token})
        assert deleted.status_code == 200, deleted.text
        assert temporaries(root) == []

    for mode, ready_line in (("pauses", b"written\n"), ("before-lock", b"created\n"), ("simultaneous", b"created\n")):
        with monkeypatch.context() as mp:
            root = tmp_path / f"live-{mode}"
            kb, client = _r26_owner(root, mp)
            old_id = int(kb.ingest_bytes(b"<p>Old worksheet.</p>", "old.html", "text/html")["document_id"])
            abandoned_paths: set[Path] = set()
            if mode == "simultaneous":
                with upload_in_child(root, "ends", lost) as ended:
                    assert ended.wait(timeout=120) == 77
                abandoned_paths = set(kb.artifact_dir.glob("*.tmp"))
                [full_temporary] = abandoned_paths
                assert full_temporary.read_bytes() == lost
            with upload_in_child(root, mode) as child:
                try:
                    assert child.stdin is not None
                    assert child.stdout is not None
                    assert select.select([child.stdout], [], [], 120)[0], mode
                    assert child.stdout.readline() == ready_line, mode
                    [temporary] = set(kb.artifact_dir.glob("*.tmp")) - abandoned_paths
                    expected_bytes = raw if mode == "pauses" else b""
                    assert temporary.read_bytes() == expected_bytes, mode
                    token = client.get(f"/api/research/{old_id}").json()["document"]["edit_token"]
                    deleted = client.delete(f"/api/research/{old_id}", params={"expected_document_token": token})
                    assert deleted.status_code == 200, (mode, deleted.text)
                    assert temporary.is_file(), (mode, temporary)
                    assert temporary.read_bytes() == expected_bytes, mode
                    assert not any(path.exists() for path in abandoned_paths), (mode, abandoned_paths)
                    child.stdin.write(b"go\n")
                    child.stdin.flush()
                    assert child.wait(timeout=120) == 0, mode
                    if mode == "simultaneous":
                        assert child.stdout.readline() == b"200\n"
                finally:
                    if child.poll() is None:
                        child.kill()
            assert [str(row["filename"]) for row in kb.documents()] == ["garden.html"], mode
            assert (len(holders(root)), temporaries(root)) == (1, []), mode
            assert _r26_exports(client, kb, raw) == (True, True), mode
            if mode == "simultaneous":
                assert holders(root, lost) == []
                assert _r26_exports(client, kb, lost) == (False, False)


def test_r28_local_terms_keywords_and_whitespace_decide_erasure_by_meaning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R27 P1 #2 to #4 and P2 #5: an embedded `@context` renames properties for this object and those
    inside it, JSON-LD keywords and codes are never text, and one rule decides whether a JSON-LD or
    `<meta>` value is a link: any whitespace, even at its ends, makes it prose.
    """
    import json

    def script(document: dict[str, object]) -> str:
        return '<script type="application/ld+json">' + json.dumps(document) + "</script>"

    def graph(fields: dict[str, object]) -> str:
        return script({"@context": "https://schema.org", "@type": "Article", **fields})

    def meta(field: str, content: str) -> str:
        return f'<meta property="{field}" content="{content}">'

    cover_is_image = {"cover": "https://schema.org/image"}
    # Each case that keeps the worksheet has a control that erases it.
    cases: tuple[tuple[str, str, str, bool], ...] = (
        ("context-image-alias", script({"@context": cover_is_image, "cover": "photos/Cobalt.jpg"}), "Cobalt", False),
        ("context-caption-alias",
         script({"@context": {"legend": "https://schema.org/caption"}, "legend": "#Cobalt"}), "Cobalt", True),
        ("context-list-with-compact-alias", script({
            "@context": ["https://schema.org", {"s": "https://schema.org/", "cover": "s:image"}],
            "cover": "photos/Cobalt.jpg",
        }), "Cobalt", False),
        ("context-term-of-a-term", script({
            "@context": {"pic": "https://schema.org/image", "cover": "pic"}, "cover": "photos/Cobalt.jpg",
        }), "Cobalt", False),
        ("context-id-typed-term", script({
            "@context": {"cover": {"@id": "https://example.org/terms#pic", "@type": "@id"}},
            "cover": "photos/Cobalt.jpg",
        }), "Cobalt", False),
        ("context-untyped-term", script({
            "@context": {"cover": {"@id": "https://example.org/terms#pic"}}, "cover": "photos/Cobalt.jpg",
        }), "Cobalt", True),
        ("context-id-typed-sentence", script({
            "@context": {"cover": {"@id": "https://example.org/terms#pic", "@type": "@id"}},
            "cover": "The Cobalt photo",
        }), "Cobalt", True),
        ("context-id-typed-term-with-a-literal", script({
            "@context": {"cover": {"@id": "https://example.org/terms#pic", "@type": "@id"}},
            "cover": {"@value": "photos/Cobalt.jpg"},
        }), "Cobalt", True),
        ("context-scoped-to-nested-object", graph({
            "hasPart": {"@context": cover_is_image, "cover": "photos/Cobalt.jpg"},
        }), "Cobalt", False),
        ("context-not-seen-by-a-sibling", graph({
            "hasPart": {"@context": cover_is_image, "name": "Garden"}, "about": {"cover": "photos/Cobalt.jpg"},
        }), "Cobalt", True),
        ("context-cleared-inside", script({
            "@context": cover_is_image, "hasPart": {"@context": None, "cover": "photos/Cobalt.jpg"},
        }), "Cobalt", True),
        ("context-cleared-in-array", script({
            "@context": cover_is_image,
            "hasPart": {"@context": [None, {"@propagate": False}], "cover": "photos/Cobalt.jpg"},
        }), "Cobalt", True),
        ("context-language-map", script({
            "@context": {"desc": {"@id": "https://schema.org/description", "@container": "@language"}},
            "desc": {"en": "/Cobalt"},
        }), "Cobalt", True),
        ("context-vocab-never-text", script({
            "@context": {"@vocab": "https://example.org/Cobalt/"}, "description": "Garden worksheet.",
        }), "Cobalt", False),
        ("type-alias", script({"@context": {"kind": "@type"}, "kind": "CobaltObject"}), "CobaltObject", False),
        ("language-alias", script({
            "@context": {"lang": "@language"}, "description": {"@value": "Garden worksheet.", "lang": "en-US"},
        }), "en-US", False),
        ("language-tag", graph({"description": {"@value": "Garden worksheet.", "@language": "en-US"}}), "en-US", False),
        ("visible-language", graph({"description": "The en-US translation."}), "en-US", True),
        ("language-tag-beside-its-text",
         graph({"description": {"@value": "The en-US translation.", "@language": "en-US"}}), "en-US", True),
        ("direction-tag", graph({"description": {"@value": "Garden worksheet.", "@direction": "rtl"}}), "rtl", False),
        ("visible-direction", graph({"description": "Set the page to rtl."}), "rtl", True),
        ("type-name", graph({"@type": ["Article", "CobaltObject"]}), "CobaltObject", False),
        ("visible-type-name", graph({"description": "A CobaltObject note."}), "CobaltObject", True),
        ("index-tag", graph({"description": {"@value": "Garden worksheet.", "@index": "Cobalt"}}), "Cobalt", False),
        ("untagged-map-entry", graph({"description": {"@none": "Cobalt worksheet."}}), "Cobalt", True),
        ("reverse-node-name", graph({"@reverse": {"author": {"@type": "Person", "name": "Cobalt"}}}), "Cobalt", True),
        ("graph-node-description", script({"@graph": [{"description": "Cobalt worksheet."}]}), "Cobalt", True),
        ("included-node-name", graph({"@included": [{"@type": "Person", "name": "Cobalt"}]}), "Cobalt", True),
        ("nested-description", graph({"@nest": {"description": "Cobalt worksheet."}}), "Cobalt", True),
        ("schema-language-code", graph({"inLanguage": "en-US"}), "en-US", False),
        ("schema-media-type", graph({"encodingFormat": "application/x-cobalt"}), "Cobalt", False),
        ("schema-file-format", graph({"fileFormat": "application/x-cobalt"}), "Cobalt", False),
        ("schema-file-format-with-leading-space", graph({"fileFormat": " Cobalt"}), "Cobalt", True),
        ("schema-file-format-with-trailing-space", graph({"fileFormat": "Cobalt "}), "Cobalt", True),
        ("image-with-spaces-at-its-ends", graph({"image": " Cobalt "}), "Cobalt", True),
        ("image-with-leading-space", graph({"image": " Cobalt"}), "Cobalt", True),
        ("image-with-trailing-space", graph({"image": "Cobalt "}), "Cobalt", True),
        ("image-without-spaces", graph({"image": "Cobalt"}), "Cobalt", False),
        ("og-image-sentence-starting-with-link",
         meta("og:image", "https://example.org is the reference for the Cobalt worksheet."), "Cobalt", True),
        ("og-description-link", meta("og:description", "https://example.org/Cobalt"), "Cobalt", False),
        ("twitter-description-irc-link", meta("twitter:description", "irc://example.org/Cobalt"), "Cobalt", False),
        ("numbered-twitter-image", meta("twitter:image0", "https://example.org/Cobalt"), "Cobalt", False),
        ("og-image-alt", meta("og:image:alt", "Cobalt worksheet."), "Cobalt", True),
        ("twitter-description-sentence-starting-with-link",
         meta("twitter:description", "https://example.org mentions Cobalt."), "Cobalt", True),
        ("og-image-with-spaces-at-its-ends", meta("og:image", " Cobalt "), "Cobalt", True),
        ("og-image-with-leading-space", meta("og:image", " Cobalt"), "Cobalt", True),
        ("og-image-with-trailing-space", meta("og:image", "Cobalt "), "Cobalt", True),
        ("og-image-without-spaces", meta("og:image", "Cobalt"), "Cobalt", False),
        ("meta-description-link", '<meta name="description" content="https://example.org/Cobalt">', "Cobalt", False),
        ("meta-description-hashtag", '<meta name="description" content="#Cobalt">', "Cobalt", True),
        ("og-locale", meta("og:locale", "en_US"), "en_US", False),
        ("og-locale-with-leading-space", meta("og:locale", " Cobalt"), "Cobalt", True),
        ("og-locale-with-trailing-space", meta("og:locale", "Cobalt "), "Cobalt", True),
        ("og-locale-alternate", meta("og:locale:alternate", "en_US"), "en_US", False),
        ("og-description-naming-a-locale", meta("og:description", "Written in en_US spelling."), "en_US", True),
        ("og-type", meta("og:type", "cobalt.worksheet"), "Cobalt", False),
        ("og-image-media-type", meta("og:image:type", "image/x-cobalt"), "Cobalt", False),
        ("twitter-card", '<meta name="twitter:card" content="Cobalt">', "Cobalt", False),
        ("twitter-title", '<meta name="twitter:title" content="Cobalt">', "Cobalt", True),
    )
    for label, fragment, term, erased in cases:
        with monkeypatch.context() as mp:
            root = tmp_path / label
            kb, client = _r26_owner(root, mp)
            raw = ("<!doctype html><html><head>" + fragment + "</head><body><p>Garden worksheet.</p></body></html>").encode()
            upload = client.post("/api/research/ingest", files={"file": ("garden.html", raw, "text/html")})
            assert upload.status_code == 200, (label, upload.text)
            assert _r26_exports(client, kb, raw) == (True, True), label
            counts = _r26_erase(client, term)
            on_disk = any(path.is_file() and path.read_bytes() == raw for path in root.rglob("*"))
            want = (1, 1, False, False, False) if erased else (0, 0, True, True, True)
            assert (*counts, on_disk, *_r26_exports(client, kb, raw)) == want, label

    # Erasure text cached by R27 (version 15) took these by spelling, so it is read again.
    from therapy.knowledge import research_ingest

    cached_by_r27 = (
        ("r27-language-tag", graph({"description": {"@value": "Garden worksheet.", "@language": "en-US"}}),
         ["Garden worksheet.", "en-US"], "en-US", False),
        ("r27-caption-alias", script({"@context": {"legend": "https://schema.org/caption"}, "legend": "#Cobalt"}),
         ["Garden worksheet."], "Cobalt", True),
    )
    for label, fragment, units, term, erased in cached_by_r27:
        with monkeypatch.context() as mp:
            root = tmp_path / label
            kb, client = _r26_owner(root, mp)
            raw = ("<!doctype html><html><head>" + fragment + "</head><body><p>Garden worksheet.</p></body></html>").encode()
            doc_id = int(kb.ingest_bytes(raw, "garden.html", "text/html")["document_id"])
            with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
                conn.execute(
                    "UPDATE research_original_text SET text = ?, extractor_version = 15 WHERE doc_id = ?",
                    (research_ingest.SEARCHABLE_PROFILE_SEPARATOR.join(units), doc_id),
                )
            assert _r26_erase(client, term) == ((1, 1) if erased else (0, 0)), label
            assert _r26_exports(client, kb, raw) == (not erased, not erased), label


def _r29_sheet(metadata: dict[str, object] | str) -> bytes:
    import json

    if isinstance(metadata, dict):
        metadata = '<script type="application/ld+json">' + json.dumps(metadata) + "</script>"
    return ("<!doctype html><html><body><p>Garden worksheet.</p>" + metadata + "</body></html>").encode()


def _r29_metadata_cases() -> tuple[tuple[str, dict[str, object] | str, bool], ...]:
    image = "photos/Cobalt.jpg"
    cover = {"cover": "https://schema.org/image"}
    property_scope = {"part": {"@id": "https://schema.org/hasPart", "@context": cover}}
    type_scope = {"Picture": {"@id": "https://schema.org/ImageObject", "@context": cover}}
    return (
        ("property-scoped-image", {
            "@context": property_scope, "part": [{"cover": image}],
        }, False),
        ("property-scoped-caption", {
            "@context": property_scope, "part": {"cover": image, "caption": "Cobalt worksheet."},
        }, True),
        ("property-scope-propagates", {
            "@context": property_scope, "part": {"about": {"cover": image}},
        }, False),
        ("property-scope-propagate-false", {
            "@context": {"part": {"@id": "https://schema.org/hasPart", "@context": {"@propagate": False, **cover}}},
            "part": {"about": {"cover": image}},
        }, True),
        ("property-scope-does-not-reach-sibling", {
            "@context": property_scope, "part": {"cover": image}, "about": {"cover": image},
        }, True),
        ("property-scope-null-clears-terms", {
            "@context": {**cover, "part": {"@id": "https://schema.org/hasPart", "@context": None}},
            "part": {"cover": image},
        }, True),
        ("type-scoped-image", {
            "@context": {**type_scope, "kind": "@type"}, "cover": image, "kind": ["Picture"],
        }, False),
        ("type-scoped-caption", {
            "@context": type_scope, "@type": "Picture", "cover": image, "caption": "Cobalt worksheet.",
        }, True),
        ("type-scope-does-not-propagate", {
            "@context": type_scope, "@type": "Picture", "about": {"cover": image},
        }, True),
        ("type-scope-restores-outer-terms", {
            "@context": {
                **cover,
                "Picture": {"@id": "https://schema.org/ImageObject", "@context": {"cover": "https://schema.org/caption"}},
            },
            "@type": "Picture", "about": {"cover": image},
        }, False),
        ("type-scope-propagate-true", {
            "@context": {"Picture": {"@id": "https://schema.org/ImageObject", "@context": {"@propagate": True, **cover}}},
            "@type": "Picture", "about": {"cover": image},
        }, False),
        ("type-scopes-use-lexical-order", {
            "@context": {
                "ZPicture": {"@id": "https://schema.org/ImageObject", "@context": cover},
                "APicture": {"@id": "https://schema.org/CreativeWork", "@context": {"cover": "https://schema.org/caption"}},
            },
            "@type": ["ZPicture", "APicture"], "cover": image,
        }, False),
        ("type-scope-applies-through-nest", {
            "@context": type_scope, "@type": "Picture", "@nest": {"cover": image},
        }, False),
        ("malformed-container-scalar", {
            "@context": {"cover": {"@id": "https://schema.org/image", "@container": {"bad": True}}},
            "cover": image,
        }, False),
        ("malformed-container-array-with-language-map", {
            "@context": {"note": {"@id": "https://schema.org/description", "@container": [{}, [], "@language"]}},
            "note": {"en": "#Cobalt"},
        }, True),
        ("microdata-description",
         '<span itemscope itemtype="https://schema.org/CreativeWork">'
         '<meta itemprop="description" content="Cobalt worksheet."></span>', True),
        ("microdata-image",
         '<span itemscope itemtype="https://schema.org/CreativeWork">'
         '<meta itemprop="image" content="photos/Cobalt.jpg"></span>', False),
        ("microdata-multiple-properties",
         '<meta itemprop="image https://schema.org/description" content="#Cobalt">', True),
        ("microdata-expanded-image",
         '<meta itemprop="http://schema.org/image" content="photos/Cobalt.jpg">', False),
        ("microdata-file-format",
         '<meta itemprop="https://schema.org/fileFormat" content="application/x-cobalt">', False),
        ("microdata-image-with-whitespace", '<meta itemprop="image" content="Cobalt ">', True),
        ("microdata-description-uri", '<meta itemprop="description" content="https://example.org/Cobalt">', False),
        ("twitter-googleplay-id", '<meta name="twitter:app:id:googleplay" content="org.Cobalt.garden">', False),
        ("twitter-iphone-id", '<meta name="twitter:app:id:iphone" content="Cobalt">', False),
        ("twitter-ipad-id", '<meta name="twitter:app:id:ipad" content="Cobalt">', False),
        ("twitter-app-id-with-whitespace", '<meta name="twitter:app:id:googleplay" content=" Cobalt">', True),
        ("twitter-app-name", '<meta name="twitter:app:name:googleplay" content="Cobalt">', True),
        ("app-links-android-package", '<meta property="al:android:package" content="org.Cobalt.garden">', False),
        ("app-links-ios-store-id", '<meta property="al:ios:app_store_id" content="Cobalt">', False),
        ("app-links-windows-app-id", '<meta property="al:windows_phone:app_id" content="Cobalt">', False),
        ("app-links-app-name", '<meta property="al:android:app_name" content="Cobalt">', True),
    )


@pytest.mark.parametrize(
    ("metadata", "erased"),
    [pytest.param(metadata, erased, id=label) for label, metadata, erased in _r29_metadata_cases()],
)
def test_r29_metadata_erasure_follows_scoped_and_schema_properties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: dict[str, object] | str, erased: bool
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch, raise_server_exceptions=False)
    raw = _r29_sheet(metadata)
    uploaded = client.post("/api/research/ingest", files={"file": ("garden.html", raw, "text/html")})
    assert uploaded.status_code == 200, uploaded.text
    assert _r26_exports(client, kb, raw) == (True, True)
    counts = _r26_erase(client, "Cobalt")
    on_disk = any(path.is_file() and path.read_bytes() == raw for path in tmp_path.rglob("*"))
    expected = (1, 1, False, False, False) if erased else (0, 0, True, True, True)
    assert (*counts, on_disk, *_r26_exports(client, kb, raw)) == expected


def test_r29_v16_cache_is_reextracted_before_erasure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.knowledge.research_ingest import (
        ERASURE_TEXT_VERSION,
        SEARCHABLE_PROFILE_SEPARATOR,
    )

    kb, client = _r26_owner(tmp_path, monkeypatch)
    kept = _r29_sheet({
        "@context": {"part": {"@id": "https://schema.org/hasPart", "@context": {"cover": "https://schema.org/image"}}},
        "part": {"cover": "photos/Cobalt.jpg"},
    })
    erased = _r29_sheet('<meta itemprop="description" content="Cobalt worksheet.">')
    ids: list[int] = []
    for name, raw in (("spring.html", kept), ("summer.html", erased)):
        uploaded = client.post("/api/research/ingest", files={"file": (name, raw, "text/html")})
        assert uploaded.status_code == 200, uploaded.text
        ids.append(int(uploaded.json()["document"]["id"]))
        assert _r26_exports(client, kb, raw) == (True, True)
    with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
        conn.executemany(
            "UPDATE research_original_text SET text = ?, extractor_version = 16 WHERE doc_id = ?",
            (
                (SEARCHABLE_PROFILE_SEPARATOR.join(("Garden worksheet.", "photos/Cobalt.jpg")), ids[0]),
                ("Garden worksheet.", ids[1]),
            ),
        )

    assert _r26_erase(client, "Cobalt") == (1, 1)
    assert [row["id"] for row in kb.documents()] == [ids[0]]
    assert sorted(path.read_bytes() for path in kb.artifact_dir.iterdir() if path.is_file()) == [kept]
    assert _r26_exports(client, kb, kept) == (True, True)
    assert _r26_exports(client, kb, erased) == (False, False)
    assert client.get("/api/data/export").json()["research_original_text_versions"] == {
        str(ids[0]): ERASURE_TEXT_VERSION,
    }


def _r30_upload_pair(client: HttpTestClient, pair: tuple[bytes, bytes]) -> tuple[int, int]:
    kept = client.post("/api/research/ingest", files={"file": ("garden.html", pair[0], "text/html")})
    erased = client.post("/api/research/ingest", files={"file": ("reading.html", pair[1], "text/html")})
    assert kept.status_code == 200, kept.text
    assert erased.status_code == 200, erased.text
    return int(kept.json()["document"]["id"]), int(erased.json()["document"]["id"])


def _r30_erase_pair(
    client: HttpTestClient,
    kb: ResearchKB,
    docs: tuple[int, int],
    pair: tuple[bytes, bytes],
    *,
    erased: tuple[int, ...] = (1,),
    value: str = "Cobalt",
) -> None:
    import base64

    assert sorted(path.read_bytes() for path in kb.artifact_dir.rglob("*") if path.is_file()) == sorted(pair)
    rule = {"kind": "never_store", "value": value}
    reviewed = client.post("/api/graph/boundaries/preview", json=rule)
    assert reviewed.status_code == 200, reviewed.text
    preview = cast(dict[str, object], reviewed.json()["preview"])
    names = ("garden.html", "reading.html")
    assert preview["research_documents"] == len(erased)
    assert preview["research_document_ids"] == [docs[index] for index in erased]
    assert preview["sample_statements"] == [names[index] for index in erased]
    confirmed = client.post(
        "/api/graph/boundaries", json=_r30_erasure_approval(rule, preview),
    )
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["removed"]["research_documents_removed"] == len(erased)
    kept = [
        (doc, name, raw)
        for index, (doc, name, raw) in enumerate(zip(docs, names, pair, strict=True))
        if index not in erased
    ]
    assert sorted(path.read_bytes() for path in kb.artifact_dir.rglob("*") if path.is_file()) == sorted(
        raw for _, _, raw in kept
    )

    exported = client.get("/api/data/export")
    assert exported.status_code == 200, exported.text
    snapshot = cast(dict[str, object], exported.json())
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    account_docs = tables["research_documents"]
    assert [(row["id"], row["filename"]) for row in account_docs] == [(doc, name) for doc, name, _ in kept]
    originals = {
        str(item["path"]): base64.b64decode(str(item["content_base64"]))
        for item in cast(list[dict[str, object]], snapshot["files"])
        if str(item["path"]).startswith("research/sources/")
    }
    assert originals == {str(row["artifact_path"]): raw for row, (_, _, raw) in zip(account_docs, kept, strict=True)}
    research_docs = cast(list[dict[str, object]], kb.export_all()["documents"])
    assert [
        (row["id"], row["filename"], base64.b64decode(str(row["artifact_base64"]))) for row in research_docs
    ] == kept


def _r30_erasure_approval(rule: dict[str, str], preview: dict[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {
        **rule,
        "expected_total": preview["total"],
        "expected_research_documents": preview["research_documents"],
        "expected_research_document_ids": preview["research_document_ids"],
        "expected_approval_token": preview["approval_token"],
    }
    if "unverified_research_documents" in preview:
        payload["expected_unverified_research_documents"] = preview["unverified_research_documents"]
    return payload


def _r30_cover(meaning: str) -> dict[str, str]:
    term = {"@id": "https://schema.org/" + meaning}
    if meaning == "image":
        term["@type"] = "@id"
    return term


def _r30_scoped_pair(kind: str, wrapped: bool) -> tuple[bytes, bytes]:
    def sheet(outer: str, inner: str) -> bytes:
        propagates = kind == "type-propagates"
        root_cover = _r30_cover(inner if propagates or kind == "property-mixed" else outer)
        scope_cover = _r30_cover(outer if propagates else inner)
        scope: dict[str, object] = {"cover": scope_cover}
        local: object = scope
        if kind.startswith("property"):
            scope["@propagate"] = False
        elif propagates:
            scope["@propagate"] = True
        if wrapped:
            local = [scope]
        if kind == "property-mixed":
            local = [None, [{"@vocab": "https://schema.org/", "cover": _r30_cover(outer)}, scope]]
        elif kind == "type-mixed-early":
            local = [{"@propagate": True, "cover": _r30_cover(outer)}, scope]
        elif kind == "type-mixed-late":
            scope["@propagate"] = True
            local = [{"cover": scope_cover}, scope]
        context: dict[str, object] = {"@vocab": "https://schema.org/", "cover": root_cover}
        child = {"about": {"cover": "#Cobalt"}}
        if kind.startswith("property"):
            context["part"] = {"@id": "https://schema.org/hasPart", "@context": local}
            return _r29_sheet({"@context": context, "part": child})
        context["Picture"] = {"@id": "https://schema.org/ImageObject", "@context": local}
        return _r29_sheet({"@context": context, "@type": "Picture", **child})

    return sheet("image", "caption"), sheet("caption", "image")


@pytest.mark.parametrize(
    ("kind", "wrapped"),
    [
        pytest.param(kind, wrapped, id=f"{kind}-{'array' if wrapped else 'object'}")
        for kind in ("property", "type-propagates", "type-default")
        for wrapped in (False, True)
    ] + [
        pytest.param("property-mixed", True, id="property-mixed"),
        pytest.param("type-mixed-early", True, id="type-mixed-early"),
        pytest.param("type-mixed-late", True, id="type-mixed-late"),
    ],
)
def test_r30_scoped_context_arrays_preserve_the_erasure_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, wrapped: bool
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch)
    pair = _r30_scoped_pair(kind, wrapped)
    # PyLD reads the propagation override at the start of the array.
    erased = (0,) if kind in ("property-mixed", "type-mixed-early") else (1,)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair, erased=erased)


def _r30_type_map_pair(kind: str, mapped: bool) -> tuple[bytes, bytes]:
    context: dict[str, object] = {
        "@vocab": "https://schema.org/",
        "cover": _r30_cover("caption"),
        "Alpha": {"@id": "https://schema.org/CreativeWork", "@context": {"cover": _r30_cover("caption")}},
        "Zulu": {"@id": "https://schema.org/ImageObject", "@context": {"cover": _r30_cover("image")}},
    }
    prop: dict[str, object] = {"@id": "https://schema.org/hasPart", "@context": {"kind": "@type"}}
    context["parts"] = prop
    implicit = "Alpha" if kind == "implicit-first" else "Zulu"
    explicit = (
        {"kind": "Zulu" if implicit == "Alpha" else "Alpha"} if kind.startswith("implicit-") else {}
    )
    parent: dict[str, object] = {}
    if kind == "nested":
        context["Parent"] = {
            "@id": "https://schema.org/CreativeWork",
            "@context": {"Zulu": {"@id": "https://schema.org/ImageObject", "@context": {"cover": _r30_cover("caption")}}},
        }
        parent["@type"] = "Parent"
    if mapped:
        prop["@container"] = "@type"

    def sheet(node: dict[str, object]) -> bytes:
        parts: dict[str, object]
        if mapped:
            parts = {implicit: {**node, **explicit}}
        else:
            types = [implicit, str(explicit["kind"])] if explicit else [implicit]
            parts = {**node, "kind": types}
        return _r29_sheet({"@context": context, **parent, "parts": parts})

    return sheet({"cover": "#Cobalt"}), sheet({"about": {"cover": "#Cobalt"}})


@pytest.mark.parametrize("kind", ["single", "implicit-first", "implicit-last", "nested"])
@pytest.mark.parametrize("mapped", [False, True], ids=["explicit-type", "type-map"])
def test_r30_type_maps_match_explicit_types_for_erasure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, mapped: bool
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch)
    pair = _r30_type_map_pair(kind, mapped)
    # Only the compact form applies Alpha's scope after Zulu's map-key scope.
    erased = (0, 1) if kind == "implicit-last" and mapped else (1,)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair, erased=erased)


@pytest.mark.parametrize("key", ["@none", "untyped"], ids=["keyword", "scoped-alias"])
def test_r30_type_map_none_and_lists_preserve_the_erasure_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    context: dict[str, object] = {
        "@vocab": "https://schema.org/",
        "cover": _r30_cover("image"),
        "Picture": {"@id": "https://schema.org/ImageObject", "@context": {"cover": _r30_cover("caption")}},
        "untyped": {"@id": "@none", "@context": {"cover": _r30_cover("caption")}},
        "parts": {"@id": "https://schema.org/hasPart", "@container": ["@set", "@type"]},
    }
    pair = (
        _r29_sheet({
            "@context": context,
            "parts": {
                "Picture": [{"cover": "Fern"}, "photos/Cobalt.jpg"],
                key: [{"cover": "#Cobalt"}],
            },
        }),
        _r29_sheet({"@context": context, "parts": {"Picture": [{"cover": "Fern"}, {"cover": "#Cobalt"}]}}),
    )
    kb, client = _r26_owner(tmp_path, monkeypatch)
    erased = (0, 1) if key == "untyped" else (1,)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair, erased=erased)


def _r30_container_pair(container: tuple[str, ...]) -> tuple[bytes, bytes]:
    def sheet(meaning: str, other: str) -> bytes:
        keyed = container != ("@graph",)
        context: dict[str, object] = {
            "@vocab": "https://schema.org/",
            "cover": _r30_cover(other if keyed else meaning),
            "Picture": {
                "@id": "https://schema.org/ImageObject",
                "@context": {"cover": _r30_cover(meaning if keyed else other)},
            },
            "parts": {
                "@id": "https://schema.org/hasPart",
                "@container": list(container),
                "@context": {"thumbnail": _r30_cover("image")},
            },
        }
        node = {"cover": "#Cobalt", "thumbnail": "photos/Cobalt.jpg"}
        return _r29_sheet({"@context": context, "@type": "Picture", "parts": {"Cobalt": node} if keyed else node})

    return sheet("image", "caption"), sheet("caption", "image")


@pytest.mark.parametrize(
    "container",
    [
        pytest.param(("@id",), id="id"),
        pytest.param(("@index",), id="index"),
        pytest.param(("@graph",), id="graph"),
        pytest.param(("@graph", "@id"), id="graph-id"),
        pytest.param(("@graph", "@index"), id="graph-index"),
    ],
)
def test_r30_id_index_and_graph_containers_keep_their_node_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, container: tuple[str, ...]
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch)
    pair = _r30_container_pair(container)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair)


@pytest.mark.parametrize("restore", [False, True], ids=["upgrade", "restore"])
@pytest.mark.parametrize("kind", ["context-array", "type-map"])
def test_r30_v17_cache_is_reextracted_before_erasure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore: bool, kind: str
) -> None:
    from therapy.knowledge import research_ingest

    pair = _r30_scoped_pair("property", True) if kind == "context-array" else _r30_type_map_pair("implicit-last", True)
    source_root = tmp_path / "before"
    with monkeypatch.context() as legacy:
        legacy.setattr(research_ingest, "ERASURE_TEXT_VERSION", 17)
        kb, client = _r26_owner(source_root, legacy)
        docs = _r30_upload_pair(client, pair)
        with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.executemany(
                "UPDATE research_original_text SET text = ?, extractor_version = 17 WHERE doc_id = ?",
                (
                    (research_ingest.SEARCHABLE_PROFILE_SEPARATOR.join(("Garden worksheet.", "#Cobalt")), docs[0]),
                    ("Garden worksheet.", docs[1]),
                ),
            )
        backup = client.get("/api/data/export")
        assert backup.status_code == 200, backup.text
        assert backup.json()["research_original_text_versions"] == {str(doc): 17 for doc in docs}

    kb, client = _r26_owner(tmp_path / "restored" if restore else source_root, monkeypatch)
    if restore:
        loaded = client.post("/api/data/restore", files={"file": ("backup.json", backup.content, "application/json")})
        assert loaded.status_code == 200, loaded.text
        with kb._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            assert dict[int, int](conn.execute(
                "SELECT doc_id, extractor_version FROM research_original_text"
            ).fetchall()) == dict.fromkeys(docs, research_ingest.ERASURE_TEXT_VERSION)

    erased = (0, 1) if kind == "type-map" else (1,)
    _r30_erase_pair(client, kb, docs, pair, erased=erased)
    with kb._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        assert dict[int, int](conn.execute(
            "SELECT doc_id, extractor_version FROM research_original_text"
        ).fetchall()) == ({} if kind == "type-map" else {docs[0]: research_ingest.ERASURE_TEXT_VERSION})


def test_r30_property_valued_index_map_classifies_keys_by_property(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W3C JSON-LD 1.1 property-valued `@index` maps turn keys into property values."""
    context: dict[str, object] = {
        "@vocab": "https://schema.org/",
        "unindexed": "@none",
        "byImage": {
            "@id": "https://schema.org/hasPart",
            "@container": "@index",
            "@index": "image",
        },
        "byCaption": {
            "@id": "https://schema.org/hasPart",
            "@container": "@index",
            "@index": "caption",
        },
    }
    pair = (
        _r29_sheet({
            "@context": context,
            "byImage": {
                "photos/Cobalt.jpg": {"name": "Fern"},
                "@none": {"name": "Fern"},
                "unindexed": {"name": "Fern"},
            },
        }),
        _r29_sheet({
            "@context": context,
            "byCaption": {
                "#Cobalt": {"name": "Fern"},
                "unindexed": {"name": "Fern"},
            },
        }),
    )
    kb, client = _r26_owner(tmp_path, monkeypatch)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair)


_R31_GRAPH_CASES = ("map_local", "map_declared", "nest", "index_empty")


def _r31_graph_pair(kind: str, compact: bool) -> tuple[bytes, bytes]:
    schema = "https://schema.org/"
    base = "https://example.org/garden/"
    value = "#Cobalt"

    def sheet(meaning: str, other: str) -> bytes:
        literal = {"@value": value} if meaning == "caption" else {"@id": base + value}
        if kind == "index_empty":
            reading = {"name": "Reading"}
            has_caption = meaning == "caption"
            if compact:
                return _r29_sheet({
                    "@context": {
                        "@vocab": schema,
                        "chapters": {"@id": schema + "hasPart", "@container": "@index", "@index": "caption"},
                    },
                    "name": "Garden",
                    "chapters": {value: [reading] if has_caption else []},
                })
            return _r29_sheet({
                schema + "name": [{"@value": "Garden"}],
                schema + "hasPart": [{
                    schema + "name": [{"@value": "Reading"}], schema + "caption": [literal],
                }] if has_caption else [],
            })
        if kind == "nest":
            if compact:
                return _r29_sheet({
                    "@context": {
                        "@version": 1.1,
                        "@vocab": schema,
                        "@base": base,
                        "entry": _r30_cover(other),
                        "fields": {"@id": "@nest", "@context": {"entry": _r30_cover(meaning)}},
                    },
                    "fields": {"entry": value},
                })
            return _r29_sheet({schema + meaning: [literal]})

        local = kind == "map_local"
        if compact:
            overrides = {"@context": {"entry": _r30_cover(meaning)}} if local else {"@type": "Alpha"}
            return _r29_sheet({
                "@context": {
                    "@vocab": schema,
                    "@base": base,
                    "parts": {"@id": schema + "hasPart", "@container": "@type"},
                    "Zulu": {"@id": schema + "CreativeWork", "@context": {"entry": _r30_cover(other)}},
                    "Alpha": {"@id": schema + "Article", "@context": {"entry": _r30_cover(meaning)}},
                },
                "parts": {"Zulu": {"entry": value, **overrides}},
            })
        types = [schema + "CreativeWork"] if local else [schema + "CreativeWork", schema + "Article"]
        return _r29_sheet({schema + "hasPart": [{"@type": types, schema + meaning: [literal]}]})

    return sheet("image", "caption"), sheet("caption", "image")


@pytest.mark.parametrize("kind", _R31_GRAPH_CASES)
@pytest.mark.parametrize("compact", [True, False], ids=["compact", "expanded"])
def test_r31_compact_and_expanded_graphs_erase_the_same_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, compact: bool
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch)
    pair = _r31_graph_pair(kind, compact)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair)


@pytest.mark.parametrize("remote_kind", ["top-level", "import", "scoped"])
def test_r31_remote_contexts_keep_erasure_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote_kind: str
) -> None:
    import socket

    from therapy.knowledge import research_ingest

    requests: list[str] = []

    def block_network(*args: object, **kwargs: object) -> None:
        requests.append(repr((args, kwargs)))
        raise OSError("JSON-LD network request")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)

    # Bundled Schema.org URLs expand offline cleanly without network requests.
    kb_schema, client_schema = _r26_owner(tmp_path / "schema", monkeypatch, raise_server_exceptions=False)
    schema_pair = (
        _r29_sheet({
            "@context": "https://www.schema.org/docs/jsonldcontext.jsonld",
            "image": "photos/Cobalt.jpg",
        }),
        _r29_sheet({
            "@context": "https://www.schema.org/docs/jsonldcontext.jsonld",
            "description": "Cobalt worksheet.",
        }),
    )
    _r30_erase_pair(client_schema, kb_schema, _r30_upload_pair(client_schema, schema_pair), schema_pair)
    assert requests == []

    # Unknown non-Schema.org remote contexts route to manual review and never authorize silent erasure.
    if remote_kind == "top-level":
        unknown_doc: dict[str, object] = {
            "@context": "https://offline-context.example/context.jsonld",
            "entry": "Cobalt worksheet.",
        }
    elif remote_kind == "import":
        unknown_doc = {
            "@context": {"@import": "https://offline-import.example/context.jsonld"},
            "entry": "Cobalt worksheet.",
        }
    else:
        unknown_doc = {
            "@context": {
                "part": {
                    "@context": "https://offline-scoped.example/context.jsonld",
                    "@id": "https://schema.org/hasPart",
                },
            },
            "part": {"entry": "Cobalt worksheet."},
        }

    pair = (
        _r29_sheet({
            "@context": "https://www.schema.org/docs/jsonldcontext.jsonld",
            "image": "photos/Cobalt.jpg",
        }),
        _r29_sheet(unknown_doc),
    )
    source = tmp_path / "unknown"
    rule = {"kind": "never_store", "value": "Cobalt"}
    with monkeypatch.context() as legacy:
        legacy.setattr(research_ingest, "ERASURE_TEXT_VERSION", 20)
        kb_old, client_old = _r26_owner(source, legacy, raise_server_exceptions=False)
        docs = _r30_upload_pair(client_old, pair)
        with kb_old._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute(
                "UPDATE research_original_text SET text = ?, unreadable_text = '', extractor_version = 20 WHERE doc_id = ?",
                ("Garden worksheet.\x1eCobalt worksheet.", docs[1]),
            )
        stale_backup = client_old.get("/api/data/export")
        assert stale_backup.status_code == 200, stale_backup.text

    for mode in ("upgrade", "restore"):
        kb, client = _r26_owner(
            tmp_path / f"restored-{remote_kind}" if mode == "restore" else source,
            monkeypatch,
            raise_server_exceptions=False,
        )
        if mode == "restore":
            loaded = client.post(
                "/api/data/restore",
                files={"file": ("backup.json", stale_backup.content, "application/json")},
            )
            assert loaded.status_code == 200, loaded.text
        reviewed = client.post("/api/graph/boundaries/preview", json=rule)
        assert reviewed.status_code == 200, reviewed.text
        preview = cast(dict[str, object], reviewed.json()["preview"])
        assert preview["total"] == 0
        assert preview["research_document_ids"] == []
        assert preview["unverified_research_documents"] == 1
        assert preview["unverified_research_document_ids"] == [docs[1]]
        assert preview["unverified_research_filenames"] == ["reading.html"]
        saved = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, preview))
        assert saved.status_code == 200, saved.text
        assert saved.json()["removed"]["research_documents_removed"] == 0
        assert saved.json()["unverified_research_documents"] == [{"id": docs[1], "filename": "reading.html"}]
        for raw in pair:
            assert _r26_exports(client, kb, raw) == (True, True)
        # Under the active rule, uploading or restoring the unknown-context document fails closed with 422.
        refused_upload = client.post(
            "/api/research/ingest",
            files={"file": ("another.html", pair[1].replace(b"Garden worksheet.", b"Another worksheet."), "text/html")},
        )
        assert refused_upload.status_code == 422, refused_upload.text
        assert "unreadable metadata" in refused_upload.json()["detail"]
        refused_restore = client.post(
            "/api/data/restore",
            files={"file": ("backup.json", stale_backup.content, "application/json")},
        )
        assert refused_restore.status_code == 422, refused_restore.text
        assert "unreadable metadata" in refused_restore.json()["detail"]
    assert requests == []


@pytest.mark.parametrize("context", [
    pytest.param(
        {"note": {"@id": "https://schema.org/description", "@container": [dict[str, object]()]}}, id="container-array",
    ),
    pytest.param(
        {"note": {"@id": "https://schema.org/description", "@container": dict[str, object]()}}, id="container-object",
    ),
    pytest.param(42, id="invalid-context"),
    pytest.param({"note": "other", "other": "note"}, id="cyclic-terms"),
])
def test_r31_malformed_json_ld_keeps_prose_erasable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: object
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch, raise_server_exceptions=False)
    pair = (
        _r29_sheet({"@context": context, "@type": "Cobalt", "note": "https://example.org/Cobalt"}),
        _r29_sheet({"@context": context, "note": "Cobalt worksheet."}),
    )
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair)


@pytest.mark.parametrize("kind", _R31_GRAPH_CASES)
@pytest.mark.parametrize("restore", [False, True], ids=["upgrade", "restore"])
def test_r31_v18_cache_refreshes_before_erasure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, restore: bool
) -> None:
    from therapy.knowledge import research_ingest

    pair = _r31_graph_pair(kind, compact=True)
    source_root = tmp_path / "before"
    rule = {"kind": "never_store", "value": "Cobalt"}
    with monkeypatch.context() as legacy:
        legacy.setattr(research_ingest, "ERASURE_TEXT_VERSION", 18)
        kb, client = _r26_owner(source_root, legacy)
        docs = _r30_upload_pair(client, pair)
        stale_docs = list(docs) if kind == "index_empty" else [docs[0]]
        with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.executemany(
                "UPDATE research_original_text SET text = ?, extractor_version = 18 WHERE doc_id = ?",
                (
                    (research_ingest.SEARCHABLE_PROFILE_SEPARATOR.join(
                        ("Garden worksheet.", "#Cobalt") if doc in stale_docs else ("Garden worksheet.",)
                    ), doc)
                    for doc in docs
                ),
            )
        response = client.post("/api/graph/boundaries/preview", json=rule)
        assert response.status_code == 200, response.text
        stale_preview = cast(dict[str, object], response.json()["preview"])
        assert stale_preview["research_document_ids"] == stale_docs
        backup = client.get("/api/data/export")
        assert backup.status_code == 200, backup.text
        assert backup.json()["research_original_text_versions"] == {str(doc): 18 for doc in docs}

    kb, client = _r26_owner(tmp_path / "restored" if restore else source_root, monkeypatch)
    if restore:
        loaded = client.post("/api/data/restore", files={"file": ("backup.json", backup.content, "application/json")})
        assert loaded.status_code == 200, loaded.text
        with kb._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            assert dict[int, int](conn.execute(
                "SELECT doc_id, extractor_version FROM research_original_text"
            ).fetchall()) == dict.fromkeys(docs, research_ingest.ERASURE_TEXT_VERSION)
    rejected = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, stale_preview))
    assert rejected.status_code == 409, rejected.text
    assert rejected.json()["detail"]["preview"]["sample_statements"] == ["reading.html"]
    _r30_erase_pair(client, kb, docs, pair)
    with kb._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        assert dict[int, int](conn.execute(
            "SELECT doc_id, extractor_version FROM research_original_text"
        ).fetchall()) == {docs[0]: research_ingest.ERASURE_TEXT_VERSION}


def _r32_json_ld_pair(case: str) -> tuple[bytes, bytes]:
    import json

    schema = "https://schema.org/"
    remote = "https://schema.org/docs/jsonldcontext.jsonld?view=local"

    def sheet(reading: bool) -> bytes:
        value = "Cobalt notes." if reading else "Garden notes."
        node: dict[str, object] = {"@context": schema, "description": value}
        if case in ("type_alias", "type_keyword", "id_alias", "id_keyword"):
            if not reading:
                node["type" if case == "type_alias" else "@type"] = "Recipe"
                node["id" if case == "id_alias" else "@id"] = "Cobalt notes"
            elif case.startswith("type"):
                node["description"] = "Recipe notes."
            node["@context"] = remote
        elif case.startswith("json_literal"):
            payload = {"details": [{"description": value}, {"schema:image": "photos/Cobalt.jpg"}]}
            if case == "json_literal_compact":
                node = {
                    "@context": {"notes": {"@id": schema + "additionalProperty", "@type": "@json"}},
                    "notes": payload,
                }
            else:
                node = {schema + "additionalProperty": [{"@type": "@json", "@value": payload}]}
        elif case == "article":
            node = {"@context": schema, "articleBody": value + " A fern grew beside the garden path in November." * 6100}
        elif case in ("trailing_comma", "raw_newline"):
            node = {"description": "Cobalt\nnotes."} if reading else {"image": "photos/Cobalt.jpg"}
            source = json.dumps(node)
            if case == "trailing_comma":
                source = source[:-1] + ",}"
            else:
                source = source.replace(r"\n", "\n")
            return _r29_sheet('<script type="application/ld+json">' + source + "</script>")
        elif case in ("value_limit", "nested", "syntax", "comments", "context_repair"):
            term = _r30_cover("caption" if reading else "image")
            node = {"@context": {"entry": term}, "entry": "#Cobalt" if reading else "Cobalt"}
            if case == "value_limit":
                node["keywords"] = ["Fern"] * 4091
            elif case == "nested":
                nested: object = "Fern"
                for _ in range(33):
                    nested = {"hasPart": nested}
                node["hasPart"] = nested
            elif case == "syntax":
                node["description"] = "Fern\nnotes with // and /* inside the string, }."
                source = json.dumps(node).replace(r"\n", "\n")
                return _r29_sheet('<script type="application/ld+json">' + source[:-1] + ',}</script>')
            elif case == "comments":
                source = json.dumps(node)
                return _r29_sheet(
                    '<script type="application/ld+json">\ufeff// context\n'
                    + source[:-1] + ' /* end */}</script>'
                )
            else:
                node["@context"] = [
                    42,
                    {"entry": term, "alpha": "beta", "beta": "alpha", "other": "alpha:word"},
                ]
        elif case == "vocab_reset":
            node = {
                "@context": [remote, False, {"@vocab": None}],
                "caption" if reading else "image": "#Cobalt" if reading else "Cobalt",
            }
        if case == "size_limit":
            return _r29_sheet('<script type="application/ld+json">' + json.dumps(node).ljust(262_145) + "</script>")
        return _r29_sheet(node)

    return sheet(False), sheet(True)


@pytest.mark.parametrize("path", ["upload", "upgrade", "restore"])
@pytest.mark.parametrize("case", [
    "type_alias", "type_keyword", "id_alias", "id_keyword", "json_literal_compact", "json_literal_expanded",
    "size_limit", "article", "value_limit", "nested", "syntax", "trailing_comma", "raw_newline",
    "comments", "vocab_reset", "context_repair",
])
def test_r32_json_ld_keeps_the_owner_erasure_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, case: str
) -> None:
    from therapy.knowledge import research_ingest

    pair = _r32_json_ld_pair(case)
    value = "Recipe" if case.startswith("type") else "Cobalt"
    if path == "upload":
        kb, client = _r26_owner(tmp_path, monkeypatch)
        docs = _r30_upload_pair(client, pair)
    else:
        source = tmp_path / "source"
        rule = {"kind": "never_store", "value": value}
        with monkeypatch.context() as legacy:
            legacy.setattr(research_ingest, "ERASURE_TEXT_VERSION", 19)
            kb, client = _r26_owner(source, legacy)
            docs = _r30_upload_pair(client, pair)
            with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
                conn.executemany(
                    "UPDATE research_original_text SET text = ?, extractor_version = 19 WHERE doc_id = ?",
                    ((value, docs[0]), ("Fern", docs[1])),
                )
            reviewed = client.post("/api/graph/boundaries/preview", json=rule)
            assert reviewed.status_code == 200, reviewed.text
            stale = cast(dict[str, object], reviewed.json()["preview"])
            assert stale["research_document_ids"] == [docs[0]]
            backup = client.get("/api/data/export")
            assert backup.status_code == 200, backup.text
            assert backup.json()["research_original_text_versions"] == {str(doc): 19 for doc in docs}

        kb, client = _r26_owner(tmp_path / "restored" if path == "restore" else source, monkeypatch)
        if path == "restore":
            restored = client.post("/api/data/restore", files={"file": ("backup.json", backup.content, "application/json")})
            assert restored.status_code == 200, restored.text
        rejected = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, stale))
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"]["preview"]["research_document_ids"] == [docs[1]]

    _r30_erase_pair(client, kb, docs, pair, value=value)
    snapshot = client.get("/api/data/export").json()
    assert snapshot["research_original_text_versions"] == {str(docs[0]): research_ingest.ERASURE_TEXT_VERSION}
    assert "research_unreadable_metadata" not in snapshot


def _r32_unreadable_pair(overflow: str) -> tuple[bytes, bytes]:
    from therapy.knowledge import research_ingest

    def sheet(reading: bool) -> bytes:
        term = _r30_cover("caption" if reading else "image")
        node: dict[str, object] = {"@context": {"entry": term}, "entry": "#Cobalt" if reading else "Cobalt"}
        if overflow == "values":
            overhead = 6 if reading else 7
            node["keywords"] = ["Fern"] * (research_ingest._JSON_LD_MAX_VALUES + 1 - overhead)  # pyright: ignore[reportPrivateUsage]
        elif overflow == "depth":
            nested: object = "Fern"
            for _ in range(research_ingest._JSON_LD_MAX_DEPTH):  # pyright: ignore[reportPrivateUsage]
                nested = {"hasPart": nested}
            node["hasPart"] = nested
        elif overflow == "semantic":
            node["@context"] = {"entry": {"@id": 7}}
        return _r29_sheet(node)

    if overflow == "truncated":
        return (
            _r29_sheet('<script type="application/ld+json">{"image": "photos/Cobalt.jpg"</script>'),
            _r29_sheet('<script type="application/ld+json">{"description": "Cobalt notes.</script>'),
        )
    if overflow == "recursion":
        opening = '<script type="application/ld+json">' + "[" * 1_200
        closing = "]" * 1_200 + "</script>"
        return (
            _r29_sheet(opening + '{"image": "photos/Cobalt.jpg"}' + closing),
            _r29_sheet(opening + '{"description": "Cobalt notes."}' + closing),
        )
    return sheet(False), sheet(True)


@pytest.mark.parametrize("overflow", ["depth", "values", "recursion", "truncated", "semantic"])
def test_r31_json_ld_expansion_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overflow: str
) -> None:
    from pyld import jsonld

    def reject_expansion(*args: object, **kwargs: object) -> None:
        pytest.fail("Unparseable or oversized JSON-LD reached expansion")

    if overflow != "semantic":
        monkeypatch.setattr(jsonld, "expand", reject_expansion)
    pair = _r32_unreadable_pair(overflow)
    kb, client = _r26_owner(tmp_path / "source", monkeypatch)
    docs = _r30_upload_pair(client, pair)
    confirmed_body = pair[1].replace(b"Garden worksheet.", b"Cobalt worksheet.")
    uploaded = client.post(
        "/api/research/ingest", files={"file": ("confirmed.html", confirmed_body, "text/html")},
    )
    assert uploaded.status_code == 200, uploaded.text
    confirmed_id = uploaded.json()["document"]["id"]

    backup = client.get("/api/data/export")
    assert backup.status_code == 200, backup.text
    assert set(backup.json()["research_unreadable_metadata"]) == {str(doc) for doc in (*docs, confirmed_id)}
    rule = {"kind": "never_store", "value": "Cobalt"}
    reviewed = client.post("/api/graph/boundaries/preview", json=rule)
    assert reviewed.status_code == 200, reviewed.text
    preview = cast(dict[str, object], reviewed.json()["preview"])
    assert preview["research_document_ids"] == [confirmed_id]
    assert preview["unverified_research_documents"] == 2
    assert preview["unverified_research_document_ids"] == list(docs)
    assert preview["unverified_research_filenames"] == ["garden.html", "reading.html"]
    for payload in (rule, {**rule, "expected_approval_token": "stale"}):
        rejected = client.post("/api/graph/boundaries", json=payload)
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"]["preview"] == preview

    saved = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, preview))
    assert saved.status_code == 200, saved.text
    assert saved.json()["removed"]["research_documents_removed"] == 1
    assert saved.json()["unverified_research_documents"] == [
        {"id": docs[0], "filename": "garden.html"}, {"id": docs[1], "filename": "reading.html"},
    ]
    assert sorted(path.read_bytes() for path in kb.artifact_dir.rglob("*") if path.is_file()) == sorted(pair)
    for raw in pair:
        assert _r26_exports(client, kb, raw) == (True, True)
    assert _r26_exports(client, kb, confirmed_body) == (False, False)

    different = pair[0].replace(b"Garden worksheet.", b"Another worksheet.")
    for raw in (different, pair[0]):
        refused = client.post("/api/research/ingest", files={"file": ("another.html", raw, "text/html")})
        assert refused.status_code == 422, refused.text
        assert "unreadable metadata" in refused.json()["detail"]
    refused = client.post("/api/data/restore", files={"file": ("backup.json", backup.content, "application/json")})
    assert refused.status_code == 422, refused.text
    assert "unreadable metadata" in refused.json()["detail"]
    assert sorted(path.read_bytes() for path in kb.artifact_dir.rglob("*") if path.is_file()) == sorted(pair)
    assert _r26_exports(client, kb, confirmed_body) == (False, False)


@pytest.mark.parametrize("path", ["upgrade", "restore"])
def test_r32_refresh_finds_unverified_html_and_invalidates_v19_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    import json

    from therapy.knowledge import research_ingest

    pair = _r32_unreadable_pair("truncated")
    source = tmp_path / "source"
    rule = {"kind": "never_store", "value": "Cobalt"}
    with monkeypatch.context() as legacy:
        legacy.setattr(research_ingest, "ERASURE_TEXT_VERSION", 19)
        kb, client = _r26_owner(source, legacy)
        docs = _r30_upload_pair(client, pair)
        with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("UPDATE research_original_text SET unreadable_text = ''")
        reviewed = client.post("/api/graph/boundaries/preview", json=rule)
        assert reviewed.status_code == 200, reviewed.text
        stale = cast(dict[str, object], reviewed.json()["preview"])
        assert stale["total"] == 0
        backup_response = client.get("/api/data/export")
        assert backup_response.status_code == 200, backup_response.text
        backup = cast(dict[str, object], backup_response.json())
        assert "research_unreadable_metadata" not in backup
        with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute("ALTER TABLE research_original_text DROP COLUMN unreadable_text")

    kb, client = _r26_owner(tmp_path / "restored" if path == "restore" else source, monkeypatch)
    if path == "restore":
        restored = client.post(
            "/api/data/restore", files={"file": ("backup.json", json.dumps(backup), "application/json")},
        )
        assert restored.status_code == 200, restored.text
    rejected = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, stale))
    assert rejected.status_code == 409, rejected.text
    preview = cast(dict[str, object], rejected.json()["detail"]["preview"])
    assert preview["total"] == 0
    assert preview["unverified_research_document_ids"] == list(docs)
    assert preview["unverified_research_filenames"] == ["garden.html", "reading.html"]
    no_token = client.post("/api/graph/boundaries", json=rule)
    assert no_token.status_code == 409, no_token.text
    assert no_token.json()["detail"]["preview"] == preview
    current = client.get("/api/data/export").json()
    assert current["research_original_text_versions"] == {str(doc): research_ingest.ERASURE_TEXT_VERSION for doc in docs}
    assert set(current["research_unreadable_metadata"]) == {str(doc) for doc in docs}
    with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
        conn.execute(
            "UPDATE research_original_text SET unreadable_text = unreadable_text || ' changed' WHERE doc_id = ?",
            (docs[0],),
        )
    changed = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, preview))
    assert changed.status_code == 409, changed.text
    fresh = cast(dict[str, object], changed.json()["detail"]["preview"])
    assert fresh["unverified_research_document_ids"] == list(docs)
    assert fresh["approval_token"] != preview["approval_token"]
    preview = fresh
    saved = client.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, preview))
    assert saved.status_code == 200, saved.text
    assert saved.json()["removed"]["research_documents_removed"] == 0
    for raw in pair:
        assert _r26_exports(client, kb, raw) == (True, True)


@pytest.mark.parametrize("limit", ["values", "depth"])
def test_r32_json_ld_at_the_structural_bound_still_expands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    from therapy.knowledge import research_ingest

    def sheet(reading: bool) -> bytes:
        term = _r30_cover("caption" if reading else "image")
        node: dict[str, object] = {"@context": {"entry": term}, "entry": "#Cobalt" if reading else "Cobalt"}
        if limit == "values":
            overhead = 6 if reading else 7
            node["keywords"] = ["Fern"] * (research_ingest._JSON_LD_MAX_VALUES - overhead)  # pyright: ignore[reportPrivateUsage]
        else:
            nested: object = "Fern"
            for _ in range(research_ingest._JSON_LD_MAX_DEPTH - 1):  # pyright: ignore[reportPrivateUsage]
                nested = {"hasPart": nested}
            node["hasPart"] = nested
        return _r29_sheet(node)

    pair = sheet(False), sheet(True)
    kb, client = _r26_owner(tmp_path, monkeypatch)
    _r30_erase_pair(client, kb, _r30_upload_pair(client, pair), pair)


def test_r32_upload_rechecks_unreadable_metadata_under_the_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kb, client = _r26_owner(tmp_path, monkeypatch)
    write_artifact = kb._write_artifact  # pyright: ignore[reportPrivateUsage]

    def write_then_activate_rule(digest: str, filename: str, raw: bytes) -> Path:
        artifact = write_artifact(digest, filename, raw)
        assert artifact.read_bytes() == raw
        with kb._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
            conn.execute(
                "INSERT INTO boundaries (kind, value, created_at) VALUES ('never_store', 'Cobalt', datetime('now'))",
            )
        return artifact

    monkeypatch.setattr(kb, "_write_artifact", write_then_activate_rule)
    raw, _ = _r32_unreadable_pair("truncated")
    refused = client.post("/api/research/ingest", files={"file": ("garden.html", raw, "text/html")})
    assert refused.status_code == 422, refused.text
    assert "unreadable metadata" in refused.json()["detail"]
    assert _r26_exports(client, kb, raw) == (False, False)
    assert not any(path.is_file() for path in kb.artifact_dir.rglob("*"))


def test_r32_json_ld_scalar_blank_and_unicode_unreadable_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kb, client = _r26_owner(tmp_path / "scalar", monkeypatch)
    scalar_pair = (
        _r29_sheet('<script type="application/ld+json">   </script><script type="application/ld+json">"https://example.org/Cobalt"</script>'),
        _r29_sheet('<script type="application/ld+json">"Cobalt notes."</script>'),
    )
    docs = _r30_upload_pair(client, scalar_pair)
    _r30_erase_pair(client, kb, docs, scalar_pair)
    snapshot = client.get("/api/data/export").json()
    assert "research_unreadable_metadata" not in snapshot

    kb2, client2 = _r26_owner(tmp_path / "unicode", monkeypatch)
    escaped_pair = (
        _r29_sheet('<script type="application/ld+json">{"image": "photos/C\\u006fbalt.jpg"</script>'),
        _r29_sheet('<script type="application/ld+json">{"description": "C\\u006fbalt notes."</script>'),
    )
    docs2 = _r30_upload_pair(client2, escaped_pair)
    rule = {"kind": "never_store", "value": "Cobalt"}
    preview = cast(dict[str, object], client2.post("/api/graph/boundaries/preview", json=rule).json()["preview"])
    assert preview["total"] == 0
    assert preview["unverified_research_document_ids"] == list(docs2)
    assert preview["unverified_research_filenames"] == ["garden.html", "reading.html"]
    stale_browser_payload = {
        **rule,
        "expected_total": 0,
        "expected_research_documents": 0,
        "expected_approval_token": preview["approval_token"],
    }
    rejected = client2.post("/api/graph/boundaries", json=stale_browser_payload)
    assert rejected.status_code == 409, rejected.text
    assert rejected.json()["detail"]["preview"] == preview
    approved = client2.post("/api/graph/boundaries", json=_r30_erasure_approval(rule, preview))
    assert approved.status_code == 200, approved.text
    assert approved.json()["removed"]["research_documents_removed"] == 0
    for raw in escaped_pair:
        assert _r26_exports(client2, kb2, raw) == (True, True)
