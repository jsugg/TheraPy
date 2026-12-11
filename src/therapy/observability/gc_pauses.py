"""How long cyclic garbage collection paused the thread that triggered it.

A collection runs on whichever thread happens to allocate past the threshold,
and over a heap holding several models a full pass is long enough to show up as
that thread's own cost. Builds report this beside their CPU time so a slow build
can be told apart from a collection it merely triggered.
"""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class HeapFreeze:
    """Summary of the startup collection and frozen permanent generation."""

    frozen: int
    collected: int
    collect_ms: float


_local = threading.local()
_install_lock = threading.Lock()
_installed = False


def _on_collection(phase: str, info: dict[str, int]) -> None:
    del info
    if phase == "start":
        _local.started = time.perf_counter()
        return
    started = getattr(_local, "started", None)
    if started is None:
        return
    _local.started = None
    _local.total_ms = getattr(_local, "total_ms", 0.0) + (
        time.perf_counter() - started
    ) * 1000


def thread_gc_ms() -> float:
    """GC pause milliseconds this thread has paid since the hook was installed."""
    return float(getattr(_local, "total_ms", 0.0))


def install_gc_pause_observer() -> None:
    """Register the collection hook once per process."""
    global _installed
    with _install_lock:
        if _installed:
            return
        gc.callbacks.append(_on_collection)
        _installed = True


#: A full pass waits for this many young collections: in effect, never.
_NO_FULL_PASS = 1 << 30
_full_pass_threshold: int | None = None


def suspend_full_collections() -> None:
    """Hold automatic FULL collections off until `freeze_startup_heap`.

    Call once, before warm-up starts. A full pass over the heap the warm-up is
    still growing runs on whichever thread allocates past the threshold and
    holds the GIL for its whole length, while the event loop is answering
    "still starting"; four or five of them ran in every start-up. Young
    collections keep running: they are short, and they keep the heap that will
    be frozen as small as it is today.
    """
    global _full_pass_threshold

    young, middle, full = gc.get_threshold()
    if _full_pass_threshold is None:
        _full_pass_threshold = full
    gc.set_threshold(young, middle, _NO_FULL_PASS)


def resume_full_collections() -> None:
    """Restore the full-pass threshold; harmless if nothing was suspended."""
    global _full_pass_threshold

    if _full_pass_threshold is None:
        return
    young, middle, _ = gc.get_threshold()
    gc.set_threshold(young, middle, _full_pass_threshold)
    _full_pass_threshold = None


def full_collections_suspended() -> bool:
    """Whether `suspend_full_collections` is in force."""
    return _full_pass_threshold is not None


def freeze_startup_heap() -> HeapFreeze:
    """Collect the young generations, then exclude the heap from cyclic GC.

    Call once, after warm-up and before serving. Only the young generations
    are collected first: a full pass here would be the longest GIL hold of the
    whole start-up. A garbage cycle that had already reached the old generation
    is therefore frozen with the live heap, as is any cycle through a frozen
    object: never reclaimed, its finalizers never run. That cost is bounded to
    the start-up heap. Frozen objects are never examined by the collector
    again, and reference counting still frees acyclic garbage. Full collections
    resume afterwards.
    """
    started = time.perf_counter()
    collected = gc.collect(1)
    collect_ms = (time.perf_counter() - started) * 1000
    gc.freeze()
    resume_full_collections()
    return HeapFreeze(
        frozen=gc.get_freeze_count(),
        collected=collected,
        collect_ms=collect_ms,
    )
