"""Versioned local multilingual embedding boundary for graph/research retrieval.

Production uses a quantized ONNX multilingual-e5-small model through FastEmbed.
Text is processed locally; only model artifacts may be downloaded into the
owner-controlled cache on first use. Tests inject a deterministic backend.

A server stack holds one copy of the weights, in its shared inference process
(LD9): the server and its conversation workers reach it through
`InferenceEmbeddingBackend`, and neither ever reads the weights itself.
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
import threading
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

import numpy as np

from therapy.observability import clock
from therapy.observability.inference_loads import build_operation
from therapy.observability.logging import emit_event

MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
MODEL_DIMENSION = 384
MODEL_FILE = "onnx/model_O4.onnx"

type EmbeddingCache = Literal["cold", "warm"]
type RecallPriority = Literal["live_recall", "departing", "background"]

#: How every embedding switch spells "on". One set, so a variable that works
#: for one of them cannot silently fail to work for another.
_TRUTHY = frozenset({"1", "true", "yes", "on"})

#: How urgently the calling task's recall is needed. Background unless a
#: caller says otherwise: only a turn someone is waiting on is live.
_RECALL_PRIORITY: ContextVar[RecallPriority] = ContextVar(
    "therapy_recall_priority", default="background"
)


@contextmanager
def recall_priority(priority: RecallPriority) -> Generator[None]:
    """Run the block's recall, and every thread it hands work to, at `priority`.

    The executors copy the caller's context, so setting it around the `await`
    of a thread hop reaches the embedding calls made in that thread.
    """
    token = _RECALL_PRIORITY.set(priority)
    try:
        yield
    finally:
        _RECALL_PRIORITY.reset(token)


#: When the calling task's recall must have answered (`time.monotonic()`), or
#: None for the backend's own deadline.
_RECALL_ENDS_AT: ContextVar[float | None] = ContextVar(
    "therapy_recall_ends_at", default=None
)


#: The share of a caller's wait its recall requests may use. The rest is for the
#: assembler to answer without them.
RECALL_REQUEST_SHARE = 0.8


def remaining_recall_deadline_s() -> float | None:
    """Remaining seconds on the active `recall_deadline`, or None if unbounded."""
    ends_at = _RECALL_ENDS_AT.get()
    if ends_at is None:
        return None
    return max(0.0, ends_at - time.monotonic())


@contextmanager
def recall_deadline(seconds: float) -> Generator[None]:
    """Bound every recall request the block makes, threads included, to `seconds`.

    Each request asks the service for no more than the time left, so a caller
    that stops waiting never leaves a thread blocked on it for longer.
    """
    token = _RECALL_ENDS_AT.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _RECALL_ENDS_AT.reset(token)


def _record_metric(name: str, value: float, attributes: dict[str, str]) -> None:
    """Record a content-free embedding metric through the manifest guard."""
    from therapy.observability import telemetry

    telemetry.record_metric(name, value, attributes)


@contextmanager
def _embedding_batch(
    cache: EmbeddingCache, *, item_count: int, character_count: int
) -> Generator[None, None, None]:
    """Time one embedding call without exposing inputs, vectors, or cache paths."""
    started = clock.now()
    outcome = "success"
    try:
        yield
    except Exception:
        outcome = "error"
        raise
    finally:
        elapsed = clock.measure(started)
        _record_metric(
            "therapy_embedding_batches_total",
            1,
            {"cache": cache, "outcome": outcome},
        )
        _record_metric("therapy_embedding_items", item_count, {"cache": cache})
        _record_metric(
            "therapy_embedding_characters", character_count, {"cache": cache}
        )
        # The batch ran and its size is counted above whatever the clock did.
        # Both instruments below are the interval -- the throughput no less
        # than the duration, since it is that duration in a denominator -- so
        # an unmeasurable one is counted and neither is published.
        if elapsed is None:
            clock.record_clock_refusal()
        else:
            _record_metric(
                "therapy_embedding_seconds",
                elapsed,
                {"cache": cache},
            )
            _record_metric(
                "therapy_embedding_characters_per_second",
                character_count / max(elapsed, 1e-9),
                {"cache": cache},
            )


@dataclass(frozen=True, slots=True)
class EmbeddingMetadata:
    """Stable identity stored with every index generation."""

    name: str
    revision: str
    dimension: int


class EmbeddingBackend(Protocol):
    """Local dense embedding port."""

    @property
    def metadata(self) -> EmbeddingMetadata:
        """Return model identity and vector dimension."""
        ...

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        """Embed passage text locally."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one retrieval query locally."""
        ...


class _EmbeddingModel(Protocol):
    """Structural subset of FastEmbed used by this adapter."""

    def embed(
        self,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        **kwargs: object,
    ) -> Iterable[object]: ...


def _weights_root(data_dir: Path | None) -> Path:
    """Where the weights are kept, before the revision is appended.

    The owner's copy belongs under their own data directory: it is downloaded
    on their machine, it stays on their machine, and it goes when the data
    goes. Nothing in it is theirs, though — it is one immutable file at one
    pinned revision — so anywhere that makes a throwaway data directory per
    run (every isolated test, every disposable server) may point this at one
    shared place and fetch it once for the machine rather than once per run.
    """
    shared = os.environ.get("THERAPY_EMBEDDINGS_CACHE_DIR")
    if shared:
        return Path(shared)
    from therapy.accounts.catalog import deployment_root

    root = data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "./data"))
    return deployment_root(root) / "models" / "embeddings"


#: The weights, once per process rather than once per backend. A backend is
#: built for every voice connection, and reading them off disk again costs
#: about a second and a half — spent, every reconnect, in the silence between
#: the owner finishing a sentence and hearing an answer. They are identical
#: copies of the same immutable file, so there is nothing to gain by keeping
#: one each. Keyed by directory because a test's data dir is not the owner's.
_loaded_models: dict[Path, _EmbeddingModel] = {}
#: Held across the read, so two connections arriving at once do not each start
#: their own download into the same directory.
_load_lock = threading.Lock()


class FastEmbedBackend:
    """Lazy CPU ONNX backend with owner-local versioned cache."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.cache_dir = _weights_root(data_dir) / MODEL_REVISION
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model: _EmbeddingModel | None = None

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(MODEL_NAME, MODEL_REVISION, MODEL_DIMENSION)

    def warm(self) -> None:
        """Read the weights now, so no turn has to wait for them later."""
        self._load()

    def weights_in_hand(self) -> bool:
        """Whether this batch will find the weights already read.

        Public because the worker's serving loop asks it from outside: the load
        has to be timed and reported separately from the embed that provoked it.

        Asked of the process, not of this backend: a freshly built backend
        that inherits weights another one loaded pays nothing, and calling
        that batch "cold" would put a load in the record that never happened.
        """
        return self._model is not None or self.cache_dir in _loaded_models

    def _load(self) -> _EmbeddingModel:
        if self._model is not None:
            return self._model
        # Serialize model loading; concurrent arrivals share the cached instance.
        with _load_lock:
            shared = _loaded_models.get(self.cache_dir)
            if shared is not None:
                self._model = shared
                return shared
            self._model = self._read_weights()
            _loaded_models[self.cache_dir] = self._model
            return self._model

    def _read_weights(self) -> _EmbeddingModel:
        started = clock.now()
        outcome = "error"
        try:
            try:
                from fastembed import TextEmbedding
                from fastembed.common.model_description import (
                    ModelSource,
                    PoolingType,
                )
            except ImportError as error:
                raise RuntimeError(
                    "fastembed is required for local semantic retrieval; "
                    "install project dependencies"
                ) from error
            supported = {
                str(item["model"]) for item in TextEmbedding.list_supported_models()
            }
            if MODEL_NAME not in supported:
                TextEmbedding.add_custom_model(
                    model=MODEL_NAME,
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf=MODEL_NAME),
                    dim=MODEL_DIMENSION,
                    model_file=MODEL_FILE,
                )
            offline = (
                os.environ.get("THERAPY_EMBEDDINGS_OFFLINE", "0").casefold() in _TRUTHY
            )
            model: _EmbeddingModel = TextEmbedding(
                model_name=MODEL_NAME,
                cache_dir=str(self.cache_dir),
                local_files_only=offline,
                revision=MODEL_REVISION,
                threads=max(1, min(os.cpu_count() or 1, 4)),
            )
            outcome = "success"
            return model
        finally:
            loaded_in = clock.measure(started)
            if loaded_in is None:
                clock.record_clock_refusal()
            else:
                _record_metric(
                    "therapy_embedding_model_load_seconds",
                    loaded_in,
                    {"outcome": outcome},
                )

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        """Embed passages with E5-required task prefix."""
        if not texts:
            return []
        cache: EmbeddingCache = "warm" if self.weights_in_hand() else "cold"
        with _embedding_batch(
            cache,
            item_count=len(texts),
            character_count=sum(map(len, texts)),
        ):
            model = self._load()
            vectors = list(model.embed([f"passage: {text}" for text in texts]))
            return [self._validated(vector) for vector in vectors]

    def embed_query(self, text: str) -> np.ndarray:
        """Embed query with E5-required task prefix."""
        if not text.strip():
            raise ValueError("query text must not be empty")
        cache: EmbeddingCache = "warm" if self.weights_in_hand() else "cold"
        with _embedding_batch(cache, item_count=1, character_count=len(text)):
            model = self._load()
            vector = next(iter(model.embed([f"query: {text}"])))
            return self._validated(vector)

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a batch of queries with E5-required task prefix in one ONNX call."""
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("query text must not be empty")
        cache: EmbeddingCache = "warm" if self.weights_in_hand() else "cold"
        with _embedding_batch(
            cache,
            item_count=len(texts),
            character_count=sum(map(len, texts)),
        ):
            model = self._load()
            vectors = list(model.embed([f"query: {text}" for text in texts]))
            return [self._validated(vector) for vector in vectors]

    def _validated(self, value: object) -> np.ndarray:
        return _unit_vector(value)


def _unit_vector(value: object) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (MODEL_DIMENSION,) or not np.isfinite(vector).all():
        raise RuntimeError(
            f"embedding model returned invalid shape/data: {vector.shape}"
        )
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise RuntimeError("embedding model returned zero vector")
    return vector / norm


#: One child per weights directory, mirroring `_loaded_models` — the process
#: holding the weights is the process-level cache now, and a test pointing at
#: its own directory must not be answered by the shared one.
_workers: dict[Path, _EmbeddingWorker] = {}
_worker_lock = threading.Lock()


def _serve_embeddings(connection: object, data_dir: str | None) -> None:
    """Own the weights for the life of the parent, and answer over the pipe.

    Runs in a spawned child. It builds an ordinary `FastEmbedBackend`, so the
    prefixes, the validation and the load path are the same code the in-process
    backend uses — this side adds a loop and nothing else. Its metrics land in a
    registry with no exporter behind it; the parent records the ones that matter,
    against the wall time it actually waited.
    """
    from multiprocessing.connection import Connection

    pipe = cast(Connection, connection)
    backend = FastEmbedBackend(Path(data_dir) if data_dir else None)
    while True:
        try:
            request = pipe.recv()
        except EOFError:
            return
        operation, payload = request
        load_seconds: float | None = None
        load_outcome: str | None = None
        try:
            # Loaded here rather than left to happen inside the embed call, so
            # the read has a duration of its own to report. A load only this
            # process can see is a load AC-14 cannot count, and an embed that
            # silently includes one reports the wrong number for both.
            if not backend.weights_in_hand():
                started = clock.now()
                load_outcome = "error"
                try:
                    backend.warm()
                    load_outcome = "success"
                finally:
                    load_seconds = clock.measure(started)
            if operation == "warm":
                result: object = None
            elif operation == "documents":
                result = backend.embed_documents(cast(list[str], payload))
            else:
                result = backend.embed_query(cast(str, payload))
        except BaseException as error:  # noqa: BLE001 - relayed, then re-raised
            # The message crosses, the traceback object does not: an arbitrary
            # exception may not be picklable, and a worker that dies trying to
            # report a failure reports nothing at all.
            pipe.send(("err", f"{type(error).__name__}: {error}", load_seconds, load_outcome))
        else:
            pipe.send(("ok", result, load_seconds, load_outcome))


class _EmbeddingWorker:
    """A live child process holding one copy of the weights."""

    def __init__(self, data_dir: Path | None) -> None:
        # Spawn, never fork: this parent already runs an event loop and several
        # thread pools, and a forked child inherits locks held by threads that
        # do not exist in it. The cost is a fresh interpreter, paid once.
        context = multiprocessing.get_context("spawn")
        self._parent_end, child_end = context.Pipe()
        self._process = context.Process(
            target=_serve_embeddings,
            args=(child_end, str(data_dir) if data_dir is not None else None),
            name="therapy-embeddings",
            daemon=True,
        )
        self._process.start()
        # The parent must not hold the child's end open, or `recv` here would
        # block forever instead of raising when the child dies.
        child_end.close()
        #: One pipe, many caller threads: a request and its reply have to stay
        #: adjacent or a query gets answered with someone else's passages.
        self._turn = threading.Lock()
        self.warmed = False
        atexit.register(self.close)

    @property
    def alive(self) -> bool:
        return self._process.is_alive()

    def ask(self, operation: str, payload: object) -> tuple[object, float | None]:
        """Run one operation over there, and say how long any load it did took."""
        build_context = build_operation()
        with self._turn:
            try:
                self._parent_end.send((operation, payload))
                kind, result, load_seconds, load_outcome = self._parent_end.recv()
                if load_outcome == "success" or kind == "ok":
                    self.warmed = True
            except (EOFError, BrokenPipeError, OSError) as error:
                if not self.warmed:
                    emit_event(
                        "embeddings.load",
                        component="knowledge",
                        operation=build_context,
                        outcome="error",
                        error_type=type(error).__name__,
                    )
                raise RuntimeError(
                    "the embedding worker exited mid-request; "
                    "retrieval is unavailable until it is replaced"
                ) from error
        if load_outcome is not None:
            emit_event(
                "embeddings.load",
                component="knowledge",
                operation=build_context,
                outcome=load_outcome,
                duration_ms=load_seconds * 1000 if load_seconds is not None else None,
            )
            if kind == "err" and operation != "warm":
                if load_seconds is None:
                    clock.record_clock_refusal()
                else:
                    _record_metric(
                        "therapy_embedding_model_load_seconds",
                        load_seconds,
                        {"outcome": load_outcome},
                    )
        if kind == "err":
            raise RuntimeError(cast(str, result))
        return result, cast("float | None", load_seconds)

    def close(self) -> None:
        """Stop the child. Idempotent, and safe to call at interpreter exit."""
        if not self._process.is_alive():
            return
        try:
            self._parent_end.close()
        except OSError:
            pass
        self._process.terminate()
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=2)


def _worker_for(data_dir: Path | None, cache_dir: Path) -> _EmbeddingWorker:
    """The child for this weights directory, replacing one that has died.

    A crashed worker must not leave retrieval permanently broken for a process
    that is otherwise healthy; the next caller pays a reload and carries on.
    """
    with _worker_lock:
        worker = _workers.get(cache_dir)
        if worker is None or not worker.alive:
            worker = _EmbeddingWorker(data_dir)
            _workers[cache_dir] = worker
        return worker


class WorkerEmbeddingBackend:
    """The same port, with the weights held in a process of their own.

    The load is not slow because it computes — it is slow because ONNX Runtime's
    session init and the tokenizer read hold the GIL, so a thread cannot get out
    of the way of the event loop and neither can a thread pool. Only a second
    interpreter can. Everything above this line is unchanged: same metadata,
    same prefixes, same validated unit vectors.
    """

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir
        self.cache_dir = _weights_root(data_dir) / MODEL_REVISION
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(MODEL_NAME, MODEL_REVISION, MODEL_DIMENSION)

    def warm(self) -> None:
        """Read the weights now, over there, so no turn has to wait for them."""
        started = clock.now()
        outcome = "error"
        try:
            # Straight to the worker: `_ask` reports the child's own load figure,
            # and a warm-up that recorded both would put one read on the record
            # twice, under two different durations.
            _worker_for(self._data_dir, self.cache_dir).ask("warm", None)
            outcome = "success"
        finally:
            loaded_in = clock.measure(started)
            if loaded_in is None:
                clock.record_clock_refusal()
            else:
                # Recorded here rather than in the child: this is the interval
                # the server was actually waiting, pipe and process start-up
                # included, and the child's own registry exports nowhere.
                _record_metric(
                    "therapy_embedding_model_load_seconds",
                    loaded_in,
                    {"outcome": outcome},
                )

    def weights_in_hand(self) -> bool:
        worker = _workers.get(self.cache_dir)
        return worker is not None and worker.alive and worker.warmed

    def _ask(self, operation: str, payload: object) -> object:
        """Ask the worker, and report any load it had to do to answer.

        The load is emitted here, in the process the server's observers watch,
        because that is the only place an assertion about connect-path loads can
        read it.
        """
        result, load_seconds = _worker_for(self._data_dir, self.cache_dir).ask(
            operation, payload
        )
        if load_seconds is not None:
            _record_metric(
                "therapy_embedding_model_load_seconds",
                load_seconds,
                {"outcome": "success"},
            )
        return result

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        """Embed passages in the worker, with the same prefix and validation."""
        if not texts:
            return []
        cache: EmbeddingCache = "warm" if self.weights_in_hand() else "cold"
        with _embedding_batch(
            cache,
            item_count=len(texts),
            character_count=sum(map(len, texts)),
        ):
            return cast(list[np.ndarray], self._ask("documents", texts))

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one query in the worker, with the same prefix and validation."""
        if not text.strip():
            raise ValueError("query text must not be empty")
        cache: EmbeddingCache = "warm" if self.weights_in_hand() else "cold"
        with _embedding_batch(cache, item_count=1, character_count=len(text)):
            return cast(np.ndarray, self._ask("query", text))


#: Texts per recall request, and their encoded bytes, kept inside the
#: service's bounds (`therapy.inference.protocol`); larger batches are split.
_REQUEST_ITEMS = 256
_REQUEST_BYTES = 3 * 1024 * 1024


def _requests(texts: list[str]) -> Generator[list[str]]:
    batch: list[str] = []
    size = 2
    for text in texts:
        cost = len(text.encode("utf-8")) * 2 + 4
        if batch and (len(batch) == _REQUEST_ITEMS or size + cost > _REQUEST_BYTES):
            yield batch
            batch, size = [], 2
        batch.append(text)
        size += cost
    if batch:
        yield batch


class InferenceEmbeddingBackend:
    """The same port, answered by the shared inference service's recall lane.

    The service builds the stack's one copy of the weights at its start-up,
    before it reports warm; this process never reads them (LD9). Each call
    names whose conversation it serves (`session_owner`) and how urgently
    (`recall_priority`), both read per call from the calling thread's context.
    """

    def __init__(self, socket_path: str, *, deadline_s: float | None = None) -> None:
        self._socket_path = socket_path
        self._deadline_s = (
            deadline_s
            if deadline_s is not None
            else float(os.environ.get("THERAPY_INFERENCE_DEADLINE_S", "120"))
        )

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(MODEL_NAME, MODEL_REVISION, MODEL_DIMENSION)

    def warm(self) -> None:
        """Ask the service once, so a lane that cannot answer is known early.

        Builds nothing: the weights were the service's before it said warm.
        """
        self.embed_query("warm")

    def _ask(
        self, kind: Literal["query", "documents"], texts: list[str]
    ) -> list[np.ndarray]:
        from therapy.inference.client import InferenceUnavailable
        from therapy.inference.recall import embed

        deadline_s = self._deadline_s
        ends_at = _RECALL_ENDS_AT.get()
        if ends_at is not None:
            deadline_s = min(deadline_s, ends_at - time.monotonic())
            if deadline_s <= 0:
                raise InferenceUnavailable("deadline")
        rows = embed(
            self._socket_path,
            kind=kind,
            texts=texts,
            priority=_RECALL_PRIORITY.get(),
            deadline_s=deadline_s,
        )
        return [_unit_vector(row) for row in rows]

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        """Embed passages in the service, with the same prefix and validation."""
        if not texts:
            return []
        with _embedding_batch(
            "warm",
            item_count=len(texts),
            character_count=sum(map(len, texts)),
        ):
            vectors: list[np.ndarray] = []
            for batch in _requests(texts):
                vectors += self._ask("documents", batch)
            return vectors

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one query in the service, with the same prefix and validation."""
        if not text.strip():
            raise ValueError("query text must not be empty")
        with _embedding_batch("warm", item_count=1, character_count=len(text)):
            (vector,) = self._ask("query", [text])
            return vector


def _inference_socket() -> str | None:
    """The shared inference service's socket, when this process's recall is there.

    Mirrors the pipeline's `_uses_inference_service`: never in test mode, whose
    stand-ins stay local, and never inside the inference process itself.
    """
    if (
        os.environ.get("THERAPY_TEST_MODE") == "1"
        or os.environ.get("THERAPY_INFERENCE_PROCESS") == "1"
    ):
        return None
    return os.environ.get("THERAPY_INFERENCE_SOCKET") or None


def backend_for(
    data_dir: Path | None = None,
) -> FastEmbedBackend | WorkerEmbeddingBackend | InferenceEmbeddingBackend:
    """The backend a process that has to stay responsive should use.

    The inference service's whenever this process runs beside one, whatever
    else is configured: one copy of the weights per stack (LD9), and no worker
    ever loads them. Otherwise out of process. `THERAPY_EMBEDDINGS_IN_PROCESS`
    is for the places where a second process is the wrong trade — a one-shot
    CLI, or a sandbox that forbids spawning — and where nothing is waiting on a
    loop anyway.

    Returns the concrete backends rather than the port: startup warms what it
    builds, and `warm` has no business on a protocol that every injected test
    double would then owe an implementation of.
    """
    socket_path = _inference_socket()
    if socket_path is not None:
        return InferenceEmbeddingBackend(socket_path)
    if os.environ.get("THERAPY_EMBEDDINGS_IN_PROCESS", "0").casefold() in _TRUTHY:
        return FastEmbedBackend(data_dir)
    return WorkerEmbeddingBackend(data_dir)


def prewarm_embeddings(data_dir: Path | None = None) -> None:
    """Read the weights before anyone is waiting on them.

    Called from startup in a worker thread. Without it the load lands inside
    the first turn — between the words being recognised and the reply being
    thought of, which is precisely the silence the owner is sitting through.
    Doing it here costs the same seconds against an empty room instead.

    Beside an inference service the weights are already read, by it; this
    asks it once, so a recall lane that cannot answer is known at startup.
    """
    backend = backend_for(data_dir)
    backend.warm()
    try:
        from therapy.knowledge.context import warm_semantic_anchors

        warm_semantic_anchors(embedder=backend)
    except Exception:
        pass


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine similarity for normalized or unnormalized finite vectors."""
    if left.shape != right.shape:
        raise ValueError("embedding dimensions differ")
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


__all__ = [
    "EmbeddingBackend",
    "EmbeddingMetadata",
    "FastEmbedBackend",
    "InferenceEmbeddingBackend",
    "MODEL_DIMENSION",
    "MODEL_NAME",
    "MODEL_REVISION",
    "RecallPriority",
    "cosine_similarity",
    "prewarm_embeddings",
    "recall_deadline",
    "recall_priority",
    "remaining_recall_deadline_s",
]
