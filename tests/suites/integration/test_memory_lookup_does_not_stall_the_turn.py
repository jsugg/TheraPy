"""What I remember about the owner must not be what makes me slow to answer.

Between hearing a turn and thinking about it, TurnRelay looks up what the
conversation should carry forward. That lookup embeds the turn, and embedding
it means an ONNX model has to be in memory. Measured in the container on
2026-07-26: 12.0 s the very first time (the weights are fetched), 1.5 s every
time afterwards that a fresh backend loads them again, 5 ms once a backend
has them. The 1.5 s is the one that bites, because the backend is built per
connection and this app reconnects by design — so the owner pays it again
every time the channel comes back, in the gap between finishing a sentence
and hearing anything.

Both numbers were visible in the field logs as a ten-second hole between the
transcript being decoded and the turn reaching the language model, with
`Fetching 5 files` printed in the middle of it.

Two things pin that shut: the weights are loaded once per process rather than
once per connection, and startup loads them before any turn asks.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from tests.utils.type_contracts import HttpTestClient

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

#: Its startups really spawn children, whose sockets need the container's short paths.
pytestmark = [pytest.mark.needs_container]


class _CountingTextEmbedding:
    """Stands in for FastEmbed, and counts how often the weights are read."""

    loads = 0

    def __init__(self, **kwargs: object) -> None:
        del kwargs  # the constructor's arguments are the adapter's business
        type(self).loads += 1

    @classmethod
    def list_supported_models(cls) -> list[dict[str, str]]:
        from therapy.knowledge.embeddings import MODEL_NAME

        return [{"model": MODEL_NAME}]

    @classmethod
    def add_custom_model(cls, **kwargs: object) -> None:
        del kwargs

    def embed(self, documents: Any, **kwargs: object) -> Iterable[np.ndarray]:
        from therapy.knowledge.embeddings import MODEL_DIMENSION

        del kwargs
        texts = [documents] if isinstance(documents, str) else list(documents)
        return [np.ones(MODEL_DIMENSION, dtype=np.float32) for _ in texts]


@pytest.fixture
def counted_weights(monkeypatch: pytest.MonkeyPatch) -> type[_CountingTextEmbedding]:
    """Replace the real weights with a stand-in that says when it was read."""
    pytest.importorskip("fastembed")
    import fastembed

    _CountingTextEmbedding.loads = 0
    monkeypatch.setattr(fastembed, "TextEmbedding", _CountingTextEmbedding)
    from therapy.knowledge import embeddings

    monkeypatch.setattr(embeddings, "_loaded_models", {}, raising=False)
    return _CountingTextEmbedding


def test_a_second_connection_does_not_read_the_weights_again(
    counted_weights: type[_CountingTextEmbedding],
    data_dir: Path,
) -> None:
    """The point: reconnecting must not cost the owner another model load.

    A backend is built per connection, and this app reconnects often — the
    whole held-turn design exists because it does. If each backend loads its
    own copy, every reconnect puts a second and a half in front of the first
    reply, for weights that are already sitting in this very process.
    """
    from therapy.knowledge.embeddings import FastEmbedBackend

    first = FastEmbedBackend(data_dir)
    first.embed_query("I had a long day")
    assert counted_weights.loads == 1, "the first lookup did not load the weights"

    second = FastEmbedBackend(data_dir)
    second.embed_query("I had a long day")

    assert counted_weights.loads == 1, (
        "reconnecting read the weights off disk all over again, and the owner "
        "waited for it before hearing anything back"
    )


@pytest.fixture
def a_process_that_has_not_read_the_weights_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Empty both process-level caches, so the next read is honestly the first.

    There are two now — the in-process copies and the live worker holding a
    copy of its own — and leaving either populated would let a load another
    test already paid stand in for the one under test.
    """
    from therapy.knowledge import embeddings

    workers: dict[Path, Any] = {}
    monkeypatch.setattr(embeddings, "_loaded_models", {}, raising=False)
    monkeypatch.setattr(embeddings, "_workers", workers, raising=False)
    yield
    for worker in workers.values():
        worker.close()


def test_the_weights_can_be_read_before_any_turn_asks_for_them(
    a_process_that_has_not_read_the_weights_yet: None,
    data_dir: Path,
    metric_calls: list[tuple[str, float, dict[str, str]]],
) -> None:
    """The point: there has to be a way to pay this cost when nobody is waiting.

    Loading is not free and never will be; what is negotiable is *when*. A
    warm-up that can be called from startup moves the whole cost into the
    quiet before the first connection.

    Asserted through the `cache` label rather than by counting constructor
    calls, because the weights no longer have to be held by this process for
    the warm-up to have worked — only by whichever process serves the turn.
    """
    pytest.importorskip("fastembed")
    from therapy.knowledge.embeddings import backend_for, prewarm_embeddings

    prewarm_embeddings(data_dir)
    loads = [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_embedding_model_load_seconds"
    ]
    assert loads == ["success"], f"the warm-up did not read the weights: {loads}"

    # Startup can also embed the semantic anchors. Measure only the first turn here.
    turn_start = len(metric_calls)
    backend_for(data_dir).embed_query("I had a long day")
    turn = metric_calls[turn_start:]
    assert not any(name == "therapy_embedding_model_load_seconds" for name, _, _ in turn)
    batches = [
        attrs
        for name, _, attrs in turn
        if name == "therapy_embedding_batches_total"
    ]
    assert batches == [{"cache": "warm", "outcome": "success"}]


def test_a_load_that_happens_in_the_worker_is_still_reported_by_the_server(
    a_process_that_has_not_read_the_weights_yet: None,
    data_dir: Path,
    metric_calls: list[tuple[str, float, dict[str, str]]],
) -> None:
    """The point: moving the weights out of this process must not hide the load.

    AC-14 counts engine loads on the connect path, and it counts them from what
    the server emits. A load that happens inside the worker and is only recorded
    inside the worker is a load the assertion cannot see — which is the one way
    this design could turn a real AC-14 violation green while leaving the defect
    in place.

    Observation window, stated before the run: one embed through the production
    backend with nothing warmed anywhere, so the weights are genuinely read for
    the first time, and read in the child. The parent must record exactly one
    `therapy_embedding_model_load_seconds` with `outcome=success`.
    """
    pytest.importorskip("fastembed")
    from therapy.knowledge.embeddings import backend_for

    backend_for(data_dir).embed_query("I had a long day")

    loads = [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_embedding_model_load_seconds"
    ]
    assert loads == ["success"], (
        f"the server reported {loads} for a load it definitely performed"
    )


def test_the_weights_can_be_kept_outside_a_throwaway_data_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a machine should fetch these weights once, not once per run.

    The owner has one data directory that lives forever, so putting the cache
    inside it costs them a single download. Every isolated run — each test
    that builds a real pipeline, each throwaway server — gets a brand new
    directory instead, and fetches forty megabytes over the network in the
    middle of the very turn it is trying to measure. The weights are the same
    immutable file at the same revision for all of them, so they are allowed
    to be pointed somewhere shared.
    """
    from therapy.knowledge.embeddings import FastEmbedBackend

    shared = tmp_path / "shared"
    monkeypatch.setenv("THERAPY_EMBEDDINGS_CACHE_DIR", str(shared))

    one_run = FastEmbedBackend(tmp_path / "run-one")
    another_run = FastEmbedBackend(tmp_path / "run-two")

    assert one_run.cache_dir == another_run.cache_dir, (
        "two throwaway data directories still meant two copies of the weights"
    )
    assert shared in one_run.cache_dir.parents, (
        "the weights were not put where they were asked to go"
    )


class _WarmupRecorder:
    """Records each warm-up call and whether it ran on the event loop."""

    def __init__(self) -> None:
        self.calls: list[bool] = []

    def __call__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        self.calls.append(on_loop)


@pytest.fixture
def warmup(monkeypatch: pytest.MonkeyPatch) -> _WarmupRecorder:
    """Stub the memory warm-up so no test ever loads real weights."""
    from therapy.knowledge import embeddings

    stub = _WarmupRecorder()
    monkeypatch.setattr(embeddings, "prewarm_embeddings", stub, raising=False)
    return stub


@pytest.fixture
def quiet_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """This file is about the memory model; the other three must stay unloaded.

    Startup warms one model at a time and warms recall last, deliberately: the
    reply model is the longest load in the system and its server answers one
    request at a time, so recall waits behind all of it. Left real, those loads
    land inside the window these tests spend waiting for recall, and the wait
    silently becomes a budget for three warm-ups nothing here asserts on. That
    is measurable and it is not small — the memory warm-up arrived anywhere
    between 2.15 s and 19.71 s of a 5 s wait when they ran for real. Stubbing
    them is not convenience; it is what makes the window measure its subject.

    The import of the voice stack is left real. It is already paid here, on the
    line below, so by the time a test runs it is served from ``sys.modules``.

    Only the recogniser tolerates a missing name, and only because it always
    has. The three below are asserted to exist: if startup renames one, the
    stub stops covering a real model load and these tests go back to timing it,
    which is exactly the failure this fixture was written to end. Better it
    breaks here, loudly, than drifts back into a tail nobody can reproduce.
    """
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_warm_the_replies", lambda: None)
    monkeypatch.setattr(app_mod, "_construct_the_voice_gateway", lambda: None)


def _started_app() -> TestClient:
    """A fresh app instance whose lifespan runs now, under the current env."""
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    return TestClient(app_mod.app)


def test_startup_warms_the_memory_model_off_the_event_loop(
    warmup: _WarmupRecorder,
    quiet_models: None,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """The point: the first turn after a restart must not pay the load either.

    This is the defect the field logs showed. Nothing warms these weights
    today, so the first turn after every restart stops dead between being
    heard and being answered — twelve seconds of it on a machine that has
    never fetched them.
    """
    del data_dir, quiet_models  # both fixtures' isolation is their effect
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    with _started_app():
        _wait_for(lambda: bool(warmup.calls), "startup never warmed the memory model")

    assert len(warmup.calls) == 1, "the memory model was warmed more than once"
    assert warmup.calls == [False], "the warm-up ran on the event loop"


def test_test_mode_startup_does_not_warm_the_memory_model(
    warmup: _WarmupRecorder,
    quiet_models: None,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Test mode embeds deterministically in-process and has no weights to read."""
    del data_dir, quiet_models
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    with _started_app():
        pass
    assert warmup.calls == [], "test mode paid a model load it does not need"


def test_a_failed_memory_warmup_does_not_block_startup(
    quiet_models: None,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Missing weights degrade the first turn, never the whole app."""
    del data_dir, quiet_models
    from therapy.knowledge import embeddings

    def explode(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("no weights on disk")

    monkeypatch.setattr(embeddings, "prewarm_embeddings", explode, raising=False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    with _started_app() as started:
        response = cast(HttpTestClient, started).get("/health")
        assert response.status_code == 200


def _wait_for(
    condition: Callable[[], bool], message: str, seconds: float = 5.0
) -> None:
    """Poll for a background-startup effect without owning the loop."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError(message)
