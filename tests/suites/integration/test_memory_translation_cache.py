"""Display translations survive a visit, but never a change of source or owner."""

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.knowledge.translation import StaleMemory, translate_statements
from therapy.knowledge.user_model import ClaimKind, UserModel
from therapy.memory import summarizer

Item = tuple[ClaimKind, int, str]
SOURCE = "I like painting."
ANSWER = "Gosto de pintar."


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    async def complete(system: str, user: str, **kwargs: object) -> str:
        batch: dict[str, str] = json.loads(user)
        calls.append(list(batch.values()))
        await asyncio.sleep(0.05)
        return json.dumps({k: ANSWER if v == SOURCE else "Leio livros." for k, v in batch.items()})

    monkeypatch.setattr(summarizer, "complete", complete)
    return calls


def _claim(model: UserModel) -> Item:
    node = model.add_user_statement("preference", SOURCE)
    assert node is not None
    return ("node", node, SOURCE)


def _translate(model: UserModel, *items: Item, language: str = "pt") -> list[str]:
    return asyncio.run(translate_statements(model, language, list(items)))[1]


def _stored(data: DataSovereignty) -> list[str]:
    with sqlite3.connect(data.db_path) as db:
        return [row[0] for row in db.execute("SELECT translated FROM memory_translations")]


def test_unchanged_wording_survives_reopen_and_unrelated_edits(
    data_dir: Path, requests: list[list[str]],
) -> None:
    model = UserModel(data_dir)
    item = _claim(model)
    revision = model.check_statements([item])
    assert _translate(model, item) == [ANSWER]
    assert model.check_statements([item]) == revision
    assert model.edit_node(item[1], never_initiate=True)
    model.add_user_statement("goal", "Read more.")
    assert _translate(UserModel(data_dir), item) == [ANSWER]
    assert requests == [[SOURCE]]
    assert _translate(model, item, language="es")
    other = UserModel(data_dir / "other")
    assert _claim(other) == item
    assert _translate(other, item) == [ANSWER]
    assert len(requests) == 3


def test_only_misses_sent_in_order_and_reverting_text_does_not_restore_cache(
    data_dir: Path, requests: list[list[str]],
) -> None:
    model = UserModel(data_dir)
    node = _claim(model)
    target = model.add_user_statement("goal", "Read more.")
    assert target
    edge_id = model.upsert_edge(node[1], target, "supports", statement="I read.", session_id="old")
    assert edge_id is not None
    assert edge_id == node[1]
    edge: Item = ("edge", edge_id, "I read.")
    assert _translate(model, node) == [ANSWER]
    assert _translate(model, edge, node) == ["Leio livros.", ANSWER]
    assert model.edit_node(node[1], statement="I draw.")
    with pytest.raises(StaleMemory):
        _translate(model, node)
    assert model.edit_node(node[1], statement=SOURCE)
    assert _translate(model, node, edge) == [ANSWER, "Leio livros."]
    assert model.edit_edge(edge_id, statement="I read books.")
    assert _translate(model, ("edge", edge_id, "I read books."), node) == ["Leio livros.", ANSWER]
    assert requests == [[SOURCE], ["I read."], [SOURCE], ["I read books."]]
    assert model.delete_node(node[1])
    assert _stored(DataSovereignty(data_dir)) == []


def test_independent_clients_share_one_inference(
    data_dir: Path, requests: list[list[str]],
) -> None:
    first = UserModel(data_dir)
    second = UserModel(data_dir)
    item = _claim(first)

    async def race() -> None:
        a, b = await asyncio.gather(*(translate_statements(m, "pt", [item]) for m in (first, second)))
        assert a == b
        assert a[1] == [ANSWER]

    asyncio.run(race())
    assert requests == [[SOURCE]]


def test_forget_restore_and_archive(data_dir: Path, requests: list[list[str]]) -> None:
    data = DataSovereignty(data_dir)
    item = _claim(data.model)
    assert _translate(data.model, item) == [ANSWER]
    snapshot = data.export_snapshot()
    assert ANSWER not in json.dumps(snapshot)
    assert "memory_translations" not in snapshot
    data.restore_snapshot(snapshot)
    assert _stored(data) == []
    assert _translate(data.model, item) == [ANSWER]
    assert len(requests) == 2
    data.model.delete_all()
    assert _stored(data) == []


@pytest.mark.parametrize("primed", [True, False])
def test_translation_only_never_store_match(
    data_dir: Path, client: HttpTestClient, requests: list[list[str]], primed: bool,
) -> None:
    data = DataSovereignty(data_dir)
    item = _claim(data.model)
    another = data.model.add_user_statement("goal", "I read.")
    assert another
    if primed:
        assert _translate(data.model, item) == [ANSWER]
    data.model.add_boundary("never_store", "pintar")
    original = {"kind": "node", "id": item[1], "statement": SOURCE}
    other = {"kind": "node", "id": another, "statement": "I read."}
    for _ in range(2):
        response = client.post("/api/graph/translations", json={"language": "pt", "items": [original, other]})
        assert response.status_code == 200
        assert response.json()["translations"] == [
            {**original, "original": True}, {**other, "statement": "Leio livros."},
        ]
        assert sorted(_stored(data)) == ["", "Leio livros."]
    assert requests == ([[SOURCE], ["I read."]] if primed else [[SOURCE, "I read."]])
    assert data.model.remove_boundary("never_store", "pintar")
    assert _translate(data.model, item, ("node", another, "I read.")) == [ANSWER, "Leio livros."]
    assert requests[-1] == [SOURCE]


def test_cancel_and_worker_crash_allow_retry(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, requests: list[list[str]],
) -> None:
    data = DataSovereignty(data_dir)
    item = _claim(data.model)
    started = asyncio.Event()

    async def wait(*args: object, **kwargs: object) -> str:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    async def cancel() -> None:
        task = asyncio.create_task(translate_statements(data.model, "pt", [item]))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with monkeypatch.context() as patch:
        patch.setattr(summarizer, "complete", wait)
        asyncio.run(cancel())
    assert _stored(data) == []
    with sqlite3.connect(data.db_path) as db:
        db.execute(
            "INSERT INTO memory_translations(node_id, language, lease, expires) VALUES (?, 'pt', 'orphan', 1)",
            (item[1],),
        )
    assert _translate(data.model, item) == [ANSWER]
    assert _stored(data) == [ANSWER]


def test_cancelling_while_reserving_does_not_block_the_next_visit(
    data_dir: Path, requests: list[list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from threading import Event

    from therapy.knowledge import translation

    data = DataSovereignty(data_dir)
    item = _claim(data.model)
    started, resume = Event(), Event()
    ensure = translation._ensure_cache  # pyright: ignore[reportPrivateUsage]

    def pause(db: sqlite3.Connection) -> None:
        ensure(db)
        started.set()
        assert resume.wait(5)

    async def cancel() -> None:
        task = asyncio.create_task(translate_statements(data.model, "pt", [item]))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(translation, "_ensure_cache", pause)
    asyncio.run(cancel())
    assert _stored(data) == []
    assert not requests


def test_privacy_change_during_mixed_batch_invalidates_the_full_response(
    data_dir: Path, requests: list[list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = DataSovereignty(data_dir)
    item = _claim(data.model)
    assert _translate(data.model, item) == [ANSWER]
    node = data.model.add_user_statement("goal", "I read.")
    assert node

    async def revoke(*args: object, **kwargs: object) -> str:
        data.model.add_boundary("never_store", "pintar")
        return '{"1":"Leio livros."}'

    monkeypatch.setattr(summarizer, "complete", revoke)
    with pytest.raises(StaleMemory):
        _translate(data.model, item, ("node", node, "I read."))
    assert _stored(data) == [""]


def test_explicit_save_does_not_discard_a_translation(
    data_dir: Path, client: HttpTestClient, requests: list[list[str]],
) -> None:
    model = UserModel(data_dir)
    node = model.upsert_node("pattern", SOURCE, session_id="old")
    assert node is not None
    item: Item = ("node", node, SOURCE)
    assert _translate(model, item) == [ANSWER]
    path = f"/api/graph/nodes/{node}"
    before = client.get(path).json()["node"]
    assert before["status"] == "observation"
    body = {"decision": "save", "statement": SOURCE, "expected_last_seen": before["last_seen"]}
    assert client.post(path + "/review", json=body).status_code == 200
    assert _translate(UserModel(data_dir), item) == [ANSWER]
    saved = client.get(path).json()["node"]
    assert saved["status"] == "confirmed"
    assert saved["statement"] == SOURCE
    assert saved["quotes"] == before["quotes"]
    assert requests == [[SOURCE]]
