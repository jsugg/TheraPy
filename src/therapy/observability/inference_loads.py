"""Every inference session this process builds, observed where it is built.

A request-path model load used to be visible only where someone had thought to
emit an event for it, so the loads nobody had thought of were invisible and the
zero-load assertion passed over them: Silero's per-connection session and the
first connection's smart-turn session were both built while a caller waited, and
neither said so. Observing the ONNX Runtime constructor itself makes every
session build announce itself, whichever library asks for it.

Once the server has declared that it is serving, a build is on a request path:
it is labelled ``operation: connection``, the label the request-path matcher
counts. Before that it is ``startup``.

A process that never declares serving labels every build ``startup`` forever,
and the matcher passes over all of them. So the inference service and each
conversation worker also say once, in the log, that they are serving
(`announce_serving`): AC-14 requires that record from each of them.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from therapy.observability.logging import emit_event

if TYPE_CHECKING:
    from types import ModuleType

#: The one record a process writes when it starts serving.
SERVING_EVENT: Final = "models.serving"

_serving = threading.Event()
_serving_lock = threading.Lock()
_install_lock = threading.Lock()
_installed = False


def declare_serving() -> None:
    """From here on, a session build is something a caller is waiting through."""
    _serving.set()


def announce_serving(
    *, component: str, index: int | None = None, incarnation: str | None = None
) -> None:
    """Declare serving, and record it once in this process's log.

    `declare_serving` leaves no trace, so a process that never reached it looks
    exactly like one that did. A worker names its slot and incarnation.
    """
    with _serving_lock:
        first = not _serving.is_set()
        declare_serving()
    if first:
        emit_event(
            SERVING_EVENT,
            component=component,
            operation="startup",
            outcome="success",
            pid=os.getpid(),
            index=index,
            incarnation=incarnation,
        )


def build_operation() -> Literal["connection", "startup"]:
    """The label a model build starting now carries."""
    return "connection" if _serving.is_set() else "startup"


def _artifact_name(path_or_bytes: object) -> str:
    if isinstance(path_or_bytes, (str, os.PathLike)):
        return os.path.basename(os.fspath(path_or_bytes))
    return "in-memory"


@contextmanager
def _session_build(artifact: object) -> Generator[None]:
    started = time.perf_counter()
    cpu_started = time.thread_time()
    operation = build_operation()
    outcome = "error"
    try:
        yield
        outcome = "success"
    finally:
        emit_event(
            "inference.session.load",
            component="inference",
            operation=operation,
            outcome=outcome,
            duration_ms=(time.perf_counter() - started) * 1000,
            cpu_ms=(time.thread_time() - cpu_started) * 1000,
            artifact=_artifact_name(artifact),
        )


def install_inference_session_observer(runtime: ModuleType | None = None) -> None:
    """Replace ``onnxruntime.InferenceSession`` with a subclass that reports.

    Every library here looks the class up on the module at call time
    (``onnxruntime.InferenceSession(...)``), so replacing the module attribute
    reaches all of them; the subclass keeps ``isinstance`` checks true.
    Idempotent. Call it from a worker thread: importing ``onnxruntime`` is not
    something the event loop should wait for.
    """
    global _installed
    with _install_lock:
        if _installed:
            return
        if runtime is None:
            import onnxruntime as runtime
        base = cast("type[Any]", runtime.InferenceSession)

        class ObservedInferenceSession(base):
            def __init__(self, path_or_bytes: object, *args: object, **kwargs: object):
                self._therapy_initializing = True
                try:
                    with _session_build(path_or_bytes):
                        super().__init__(path_or_bytes, *args, **kwargs)  # pyright: ignore[reportUnknownMemberType]
                finally:
                    self._therapy_initializing = False

            def _create_inference_session(
                self, *args: object, **kwargs: object
            ) -> None:
                create = cast("Callable[..., None]", super()._create_inference_session)  # pyright: ignore[reportUnknownMemberType]
                if self._therapy_initializing:
                    create(*args, **kwargs)
                else:
                    with _session_build(getattr(self, "_model_path", None)):
                        create(*args, **kwargs)

        ObservedInferenceSession.__name__ = base.__name__
        ObservedInferenceSession.__qualname__ = base.__qualname__
        setattr(runtime, "InferenceSession", ObservedInferenceSession)  # noqa: B010
        _installed = True


_sentence_model_observed = False
_OBSERVED_MARK = "_therapy_observed"


def install_sentence_model_observer(punkt: ModuleType | None = None) -> None:
    """Make every Punkt sentence-model load report itself, like a session build.

    pipecat splits each reply into sentences with nltk's Punkt model, whose
    parameters are read from disk the first time a language is used — on the
    event loop, inside the first turn, and silently. Wrapping ``load_lang`` on
    the class reaches every instance however it was looked up. Idempotent.
    """
    global _sentence_model_observed
    with _install_lock:
        if _sentence_model_observed:
            return
        if punkt is None:
            from nltk.tokenize import punkt
        tokenizer = cast("type[Any]", punkt.PunktTokenizer)
        load_lang = tokenizer.load_lang
        # The class is process-wide; a reset module flag must not wrap it twice.
        if getattr(load_lang, _OBSERVED_MARK, False):
            _sentence_model_observed = True
            return

        @functools.wraps(load_lang)
        def observed_load_lang(self: object, lang: str = "english") -> None:
            started = time.perf_counter()
            cpu_started = time.thread_time()
            outcome = "error"
            try:
                load_lang(self, lang)
                outcome = "success"
            finally:
                emit_event(
                    "nlp.sentence_model.load",
                    component="inference",
                    operation="connection" if _serving.is_set() else "startup",
                    outcome=outcome,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    cpu_ms=(time.thread_time() - cpu_started) * 1000,
                    artifact=f"punkt_tab/{lang}",
                )

        setattr(observed_load_lang, _OBSERVED_MARK, True)  # noqa: B010
        tokenizer.load_lang = observed_load_lang
        _sentence_model_observed = True
