"""The GC pause hook charges each collection to the thread that ran it."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import textwrap
import threading
from typing import TypedDict, cast

import pytest

from therapy.observability import gc_pauses


class _HeapFreezePayload(TypedDict):
    frozen: int
    collected: int
    collect_ms: float
    cycle_is_tracked: bool
    graph_is_absent: bool


def test_a_collection_is_charged_to_the_thread_that_ran_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The interpreter keeps its own reference to `gc.callbacks`; the real list
    # is used and the hook removed afterwards.
    monkeypatch.setattr(gc_pauses, "_installed", False)
    registered_before = gc.callbacks.count(gc_pauses._on_collection)  # pyright: ignore[reportPrivateUsage]
    try:
        gc_pauses.install_gc_pause_observer()
        gc_pauses.install_gc_pause_observer()
        added = gc.callbacks.count(gc_pauses._on_collection) - registered_before  # pyright: ignore[reportPrivateUsage]
        assert added == 1, "installing twice registered the hook twice"

        before = gc_pauses.thread_gc_ms()
        gc.collect()
        mine = gc_pauses.thread_gc_ms() - before
    finally:
        while gc.callbacks.count(gc_pauses._on_collection) > registered_before:  # pyright: ignore[reportPrivateUsage]
            gc.callbacks.remove(gc_pauses._on_collection)  # pyright: ignore[reportPrivateUsage]

    other: list[float] = []
    worker = threading.Thread(target=lambda: other.append(gc_pauses.thread_gc_ms()))
    worker.start()
    worker.join()

    assert mine > 0, "a full collection on this thread was not charged to it"
    assert other == [0.0], "a thread that collected nothing was charged a pause"


def test_freeze_startup_heap_collects_cycles_and_removes_the_live_graph() -> None:
    """Heap freezing is isolated because it cannot be undone in this process."""
    script = textwrap.dedent(
        f"""
        import gc
        import json
        import sys

        sys.path[:0] = {sys.path!r}

        from therapy.observability.gc_pauses import freeze_startup_heap

        class Cycle:
            pass

        anchor = []
        graph = [{{"anchor": anchor, "index": index}} for index in range(50_000)]
        cycle = Cycle()
        cycle.link = cycle
        del cycle

        result = freeze_startup_heap()
        tracked = gc.get_objects()
        samples = (graph[0], graph[len(graph) // 2], graph[-1])
        print(json.dumps({{
            "frozen": result.frozen,
            "collected": result.collected,
            "collect_ms": result.collect_ms,
            "cycle_is_tracked": any(isinstance(item, Cycle) for item in tracked),
            "graph_is_absent": all(
                not any(item is sample for item in tracked) for sample in samples
            ),
        }}))
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = cast(_HeapFreezePayload, json.loads(completed.stdout))

    assert payload["frozen"] >= 50_000
    assert payload["collected"] >= 1
    assert payload["collect_ms"] >= 0
    assert not payload["cycle_is_tracked"]
    assert payload["graph_is_absent"]


_FULL_PASSES_DURING_A_BUILD = """
import gc
import json
import sys

sys.path[:0] = {path!r}

from therapy.observability import gc_pauses

full_passes = []
gc.callbacks.append(
    lambda phase, info: full_passes.append(1)
    if phase == "stop" and info["generation"] == 2
    else None
)
if {suspend!r}:
    gc_pauses.suspend_full_collections()
suspended = gc_pauses.full_collections_suspended()
graph = [{{"index": index, "items": [index]}} for index in range(200_000)]
passes_during_build = len(full_passes)
gc_pauses.freeze_startup_heap()
print(json.dumps({{
    "suspended": suspended,
    "passes_during_build": passes_during_build,
    "resumed": not gc_pauses.full_collections_suspended(),
    "collecting": gc.isenabled(),
}}))
"""


def _full_passes_during_a_build(*, suspend: bool) -> dict[str, object]:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _FULL_PASSES_DURING_A_BUILD.format(path=sys.path, suspend=suspend),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return cast("dict[str, object]", json.loads(completed.stdout))


def test_a_suspended_warm_up_makes_no_full_pass_over_the_heap_it_grows() -> None:
    """Full passes are held off while young collections keep running.

    The control build is the positive witness: the same graph built without the
    suspension does run full passes, so a zero below is the suspension's doing.
    """
    control = _full_passes_during_a_build(suspend=False)
    suspended = _full_passes_during_a_build(suspend=True)

    assert cast("int", control["passes_during_build"]) >= 1, control
    assert suspended["suspended"] is True, suspended
    assert suspended["passes_during_build"] == 0, suspended
    assert suspended["resumed"] is True, suspended
    assert suspended["collecting"] is True, suspended
