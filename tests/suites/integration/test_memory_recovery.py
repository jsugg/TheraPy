"""No linked, unprocessed work may escape the reviewed historical pilot."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from therapy.knowledge import distill, recovery
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.store import pending_distillation_sources

DATE = "2021-01-04T12:00:01+00:00"
TEXT = "I enjoy restoring clocks."
EXTRACTION = json.dumps([{
    "kind": "node", "type": "preference", "statement": "Enjoys restoring clocks.",
    "quotes": ["restoring clocks"],
}])


@pytest.fixture
def legacy(tmp_path: Path) -> Iterator[tuple[UserModel, sqlite3.Connection]]:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "voice", "en", "Hello", pending_observation=True)
    model.drain_pending_turn_observations()
    model.apply_distillation(
        session_id=sid, extractor_version=distill.EXTRACTOR_VERSION, candidates=[], inbox_ids=[1],
    )
    model.mark_distillation_graduated(sid, extractor_version=distill.EXTRACTOR_VERSION)
    tid = store.add_turn(sid, "user", "voice", "en", TEXT, client_turn_id="voice")
    aid = store.add_turn(sid, "assistant", "voice", "en", "Tell me more.")
    store.end_session(sid, "Clocks")
    store.ensure_recap(sid, "Clocks")
    with closing(sqlite3.connect(tmp_path / "therapy-v2.db")) as db:
        with db:
            db.execute("UPDATE sessions SET started_at='2021-01-04T10:00:00Z'")
            db.execute("UPDATE distillation_runs SET finished_at='2021-01-04T11:00:00Z'")
            db.execute("UPDATE turns SET ts=?, presentation_seq=2, observation_state=NULL WHERE id=?", (DATE, tid))
            db.execute("UPDATE turns SET answers_turn_id=? WHERE id=?", (tid, aid))
            db.execute("""
                INSERT INTO voice_intake(client_turn_id,session_id,session_ordinal,sample_rate,
                    sample_count,sha256,state,created_at,updated_at,assistant_turn_id,presentation_seq)
                VALUES ('voice',?,1,16000,100,'fixture','completed',?,?,?,2)
            """, (sid, DATE, DATE, aid))
            db.execute("""
                INSERT INTO observation_inbox(session_id,text,language,client_turn_id,created_at)
                VALUES (?,?,'en','voice',?)
            """, (sid, TEXT, DATE))
        assert tid == 2
        assert pending_distillation_sources(db) == []
        yield model, db


def test_unapproved_source_never_reaches_the_ordinary_worker(
    legacy: tuple[UserModel, sqlite3.Connection],
) -> None:
    model, db = legacy
    source = recovery.inspect(model, 2)
    assert source is not None
    assert TEXT not in repr(source)
    with pytest.raises(PermissionError):
        recovery.apply(model, source, admit=lambda _: None)
    assert pending_distillation_sources(db) == []
    assert db.execute("SELECT observation_state FROM turns WHERE id=2").fetchone() == (None,)


def fixture_review(source: recovery.Source, output: str = EXTRACTION) -> recovery.Review:
    return recovery.Review(source, "fixture-permission", "fixture-route", datetime.now(UTC) + timedelta(minutes=1), output)


def test_pilot_dates_ledger_retry_and_cohort_rollback(
    legacy: tuple[UserModel, sqlite3.Connection],
) -> None:
    model, db = legacy
    ledger = db.execute("SELECT * FROM distillation_runs").fetchall()
    source = recovery.inspect(model, 2)
    assert source is not None
    reviewed = fixture_review(source)
    receipt = recovery.apply(model, source, admit=lambda _: reviewed)
    assert receipt is not None
    assert recovery.inspect(model, 2) is None
    assert recovery.apply(model, source, admit=lambda _: pytest.fail("duplicate admission")) is None
    assert pending_distillation_sources(db) == []
    assert db.execute("SELECT * FROM distillation_runs").fetchall() == ledger
    assert db.execute("SELECT COUNT(*) FROM observation_inbox WHERE processed_at IS NOT NULL").fetchone() == (2,)
    node, = model.nodes()
    assert node["first_seen"] == node["last_seen"] == DATE
    assert node["never_initiate"]
    evidence, = model.evidence("node", node["id"])
    assert (evidence["source_turn_id"], evidence["observed_at"], evidence["language"]) == (2, DATE, "en")
    other = model.add_user_statement("preference", "Enjoys swimming.")
    assert other is not None
    with db:
        db.executemany(
            "INSERT INTO semantic_embeddings VALUES ('node', ?, 'test', '1', 1, 'fixture', X'00', 'now')",
            [(str(node["id"]),), (str(other),)],
        )
    recovery.rollback(model, receipt)
    assert db.execute("SELECT entity_id FROM semantic_embeddings").fetchall() == [(str(other),)]
    assert [n["id"] for n in model.nodes()] == [other]
    assert not model.evidence("node", node["id"])
    assert recovery.inspect(model, 2) is not None
    assert pending_distillation_sources(db) == []
    assert db.execute("SELECT * FROM distillation_runs").fetchall() == ledger
    assert db.execute("SELECT id FROM observation_inbox WHERE processed_at IS NOT NULL").fetchall() == [(1,)]


@pytest.mark.parametrize("fault", [
    "UPDATE sessions SET lease_g=lease_g+1",
    "UPDATE sessions SET ended_at=NULL",
    "UPDATE turns SET observation_state='pending' WHERE id=2",
    "UPDATE turns SET language='es' WHERE id=2",
    "UPDATE turns SET role='assistant' WHERE id=2",
    "UPDATE turns SET text='Private' WHERE id=2",
    "UPDATE turns SET answers_turn_id=NULL WHERE id=3",
    "UPDATE voice_intake SET presentation_seq=8",
    "UPDATE observation_inbox SET client_turn_id='another' WHERE id=2",
    "UPDATE observation_inbox SET text='Edited' WHERE id=2",
    "UPDATE distillation_runs SET state='failed'",
    "UPDATE session_artifact_state SET status='suppressed' WHERE artifact='distill'",
    "DELETE FROM turns WHERE id=2",
    "INSERT INTO ambiguous_observation_turns VALUES (2)",
    "INSERT INTO ambiguous_observations VALUES (2)",
    "INSERT INTO boundaries(kind,value,created_at) VALUES ('never_store','clocks','2021-01-05')",
    "INSERT INTO tombstones VALUES ('test','node','2021-01-05')",
    "UPDATE observation_seal SET max_turn_id=1",
    "CREATE TABLE owner_restore_generation(id,token); INSERT INTO owner_restore_generation VALUES (1,'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')",
])
def test_changed_source_blocks_repair(
    legacy: tuple[UserModel, sqlite3.Connection], fault: str,
) -> None:
    model, db = legacy
    source = recovery.inspect(model, 2)
    assert source is not None
    db.executescript(fault)
    with pytest.raises(PermissionError):
        recovery.apply(model, source, admit=lambda _: pytest.fail("stale source admitted"))
    assert not model.nodes()
    assert pending_distillation_sources(db) == []


@pytest.mark.parametrize("failure", ["expired", "wrong-source", "malformed", "no-evidence", "conflict", "revoked", "interrupt"])
def test_unauthorized_or_incomplete_review_rolls_back_entirely(
    legacy: tuple[UserModel, sqlite3.Connection], failure: str,
) -> None:
    from dataclasses import replace

    model, db = legacy
    if failure == "conflict":
        model.add_user_statement("preference", "Enjoys restoring clocks.")
    source = recovery.inspect(model, 2)
    assert source is not None
    before = model.nodes()
    approved = fixture_review(source)
    if failure == "expired":
        approved = replace(approved, expires_at=datetime.now(UTC) - timedelta(seconds=1))
    if failure == "wrong-source":
        approved = replace(approved, source=replace(source, inbox_id=1))
    if failure == "malformed":
        approved = fixture_review(source, "[{")
    if failure == "no-evidence":
        approved = fixture_review(source, EXTRACTION.replace("restoring clocks", "flying kites"))
    calls = 0

    def admit(_source: recovery.Source) -> recovery.Review | None:
        nonlocal calls
        calls += 1
        if calls > 1:
            assert pending_distillation_sources(db) == []
            if failure == "revoked":
                return None
            if failure == "interrupt":
                raise InterruptedError
        return approved

    with pytest.raises((PermissionError, ValueError, InterruptedError)):
        recovery.apply(model, source, admit=admit)
    assert recovery.inspect(model, 2) == source
    assert model.nodes() == before
    assert pending_distillation_sources(db) == []


@pytest.mark.parametrize("decision", ["corrected", "deleted", "private"])
def test_rollback_respects_intervening_owner_decisions(
    legacy: tuple[UserModel, sqlite3.Connection], decision: str,
) -> None:
    model, db = legacy
    source = recovery.inspect(model, 2)
    assert source is not None
    review = fixture_review(source)
    receipt = recovery.apply(model, source, admit=lambda _: review)
    assert receipt is not None
    node, = model.nodes()
    if decision == "corrected":
        assert model.edit_node(node["id"], statement="No longer restores clocks.")
    elif decision == "deleted":
        model.delete_node(node["id"])
    else:
        model.add_boundary("never_store", "clocks")
    current = model.nodes()
    with pytest.raises(PermissionError):
        recovery.rollback(model, receipt)
    assert model.nodes() == current
    assert pending_distillation_sources(db) == []


def test_reviewed_no_fact_can_finish_once_without_creating_a_claim(
    legacy: tuple[UserModel, sqlite3.Connection],
) -> None:
    model, db = legacy
    source = recovery.inspect(model, 2)
    assert source is not None
    empty = fixture_review(source, "[]")
    receipt = recovery.apply(model, source, admit=lambda _: empty)
    assert receipt is not None
    assert receipt.node_id is None
    assert recovery.apply(model, source, admit=lambda _: pytest.fail("repeat")) is None
    assert pending_distillation_sources(db) == []
    assert not model.nodes()
    recovery.rollback(model, receipt)
    assert recovery.inspect(model, 2) is not None


def test_pilot_rechecks_after_reentrant_read_only_admission(
    legacy: tuple[UserModel, sqlite3.Connection],
) -> None:
    model, db = legacy
    source = recovery.inspect(model, 2)
    assert source is not None
    reviewed = fixture_review(source)
    calls = 0

    def admit(check: recovery.Source) -> recovery.Review | None:
        nonlocal calls
        calls += 1
        assert recovery.inspect(model, check.inbox_id) == source
        return reviewed if calls == 1 else None

    with pytest.raises(PermissionError):
        recovery.apply(model, source, admit=admit)
    assert recovery.inspect(model, 2) == source
    assert not model.nodes()
    assert pending_distillation_sources(db) == []


@pytest.mark.parametrize("outcome", ["failed", "historical_success", "current_success", "boundaries"])
def test_inventory_never_links_or_reprocesses(
    legacy: tuple[UserModel, sqlite3.Connection], outcome: str,
) -> None:
    model, db = legacy
    with db:
        if outcome == "historical_success":
            db.execute("UPDATE distillation_runs SET extractor_version='v2'")
        elif outcome == "failed":
            db.execute("UPDATE distillation_runs SET state='failed'")
        elif outcome == "boundaries":
            model.add_boundary("never_store", "unrelated")
    before = list(db.iterdump())
    counts = recovery.inventory(model.data_dir)
    assert counts["unlinked"] == 1
    assert counts[outcome] == 1
    assert counts["sql_matches"] == int(outcome == "current_success")
    assert pending_distillation_sources(db) == []
    assert list(db.iterdump()) == before
