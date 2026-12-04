from __future__ import annotations

from pathlib import Path

import pytest

from therapy.knowledge.user_model import UserModel
from therapy.server import app


def test_deleting_an_absent_edge_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    monkeypatch.setattr(app, "_model", lambda: model)
    assert app.delete_edge(123456) == {"deleted": 123456}
    assert app.delete_edge(123456) == {"deleted": 123456}


def test_repeated_edge_deletion_preserves_its_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    monkeypatch.setattr(app, "_model", lambda: model)
    source = model.upsert_node("thread", "Planning")
    target = model.upsert_node("pattern", "Uses a checklist")
    assert source is not None
    assert target is not None
    edge = model.upsert_edge(source, target, "supports", statement="Planning helps")
    assert edge is not None
    assert app.delete_edge(edge) == {"deleted": edge}
    assert model.get_edge(edge) is None
    assert app.delete_edge(edge) == {"deleted": edge}
    assert model.upsert_edge(source, target, "supports", statement="Planning helps") is None


def test_deleting_a_boundary_twice_keeps_other_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    monkeypatch.setattr(app, "_model", lambda: model)
    model.add_boundary("never_store", "private")
    model.add_boundary("never_store", "keep")
    body = app.BoundaryRequest(kind="never_store", value="private")
    first = app.remove_boundary(body)
    assert [row["value"] for row in model.boundaries("never_store")] == ["keep"]
    assert app.remove_boundary(body) == first


def test_deleting_a_never_created_boundary_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    monkeypatch.setattr(app, "_model", lambda: model)
    assert app.remove_boundary(app.BoundaryRequest(kind="never_store", value="absent")) == {
        "boundaries": model.boundaries()
    }
