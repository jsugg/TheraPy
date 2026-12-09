"""Child load failures remain visible to the parent's load matcher."""

from __future__ import annotations

import threading
from multiprocessing.connection import Connection
from pathlib import Path
from typing import cast

import pytest

from therapy.knowledge import embeddings


class _Pipe:
    def __init__(self, response: object = None) -> None:
        self.response = response
        self.sent: list[object] = []
        self.reads = 0

    def send(self, value: object) -> None:
        self.sent.append(value)

    def recv(self) -> object:
        self.reads += 1
        if self.reads > 1:
            raise EOFError
        return self.response


def test_failed_child_warm_carries_a_load_measurement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(_self: embeddings.FastEmbedBackend) -> None:
        raise RuntimeError("bad weights")

    monkeypatch.setattr(embeddings.FastEmbedBackend, "warm", fail)

    def measure(_start: float) -> float:
        return 0.25

    monkeypatch.setattr(embeddings.clock, "measure", measure)
    pipe = _Pipe(("query", "text"))
    embeddings._serve_embeddings(pipe, str(tmp_path))  # pyright: ignore[reportPrivateUsage]
    assert pipe.sent == [("err", "RuntimeError: bad weights", 0.25, "error")]


def test_parent_reports_failed_child_load_before_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = object.__new__(embeddings._EmbeddingWorker)  # pyright: ignore[reportPrivateUsage]
    pipe = _Pipe(("err", "RuntimeError: bad weights", 0.25, "error"))
    worker._parent_end = cast("Connection", pipe)  # pyright: ignore[reportPrivateUsage]
    worker._turn = threading.Lock()  # pyright: ignore[reportPrivateUsage]
    worker.warmed = False
    events: list[dict[str, object]] = []
    metrics: list[tuple[str, float, dict[str, str]]] = []

    def record(name: str, **fields: object) -> None:
        events.append({"name": name, **fields})

    monkeypatch.setattr(embeddings, "emit_event", record)

    def metric(name: str, value: float, attributes: dict[str, str]) -> None:
        metrics.append((name, value, attributes))

    monkeypatch.setattr(embeddings, "_record_metric", metric)
    with pytest.raises(RuntimeError, match="bad weights"):
        worker.ask("query", "text")
    assert [(e["name"], e["outcome"], e["duration_ms"]) for e in events] == [
        ("embeddings.load", "error", 250.0)
    ]
    assert metrics == [
        ("therapy_embedding_model_load_seconds", 0.25, {"outcome": "error"})
    ]
    assert not worker.warmed


def test_a_child_that_dies_while_loading_still_reports_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = object.__new__(embeddings._EmbeddingWorker)  # pyright: ignore[reportPrivateUsage]
    pipe = _Pipe()
    pipe.reads = 1
    worker._parent_end = cast("Connection", pipe)  # pyright: ignore[reportPrivateUsage]
    worker._turn = threading.Lock()  # pyright: ignore[reportPrivateUsage]
    worker.warmed = False
    events: list[dict[str, object]] = []

    def record(name: str, **fields: object) -> None:
        events.append({"name": name, **fields})

    monkeypatch.setattr(embeddings, "emit_event", record)
    with pytest.raises(RuntimeError, match="exited mid-request"):
        worker.ask("query", "text")
    assert [(e["name"], e["outcome"]) for e in events] == [("embeddings.load", "error")]


def test_successful_child_load_retires_cold_state_before_an_operation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from _thread import LockType

    worker = object.__new__(embeddings._EmbeddingWorker)  # pyright: ignore[reportPrivateUsage]
    pipe = _Pipe(("err", "operation failed", 0.25, "success"))
    worker._parent_end = cast("Connection", pipe)  # pyright: ignore[reportPrivateUsage]
    worker.warmed = False
    warmth_at_unlock: list[bool] = []

    class Turn:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_args: object) -> None:
            warmth_at_unlock.append(worker.warmed)

    worker._turn = cast("LockType", Turn())  # pyright: ignore[reportPrivateUsage]
    events: list[tuple[str, object]] = []

    def record(name: str, **fields: object) -> None:
        events.append((name, fields["outcome"]))

    monkeypatch.setattr(embeddings, "emit_event", record)
    with pytest.raises(RuntimeError, match="operation failed"):
        worker.ask("query", "text")
    with pytest.raises(RuntimeError, match="exited mid-request"):
        worker.ask("query", "text")
    assert warmth_at_unlock == [True, True]
    assert worker.warmed
    assert events == [("embeddings.load", "success")]
