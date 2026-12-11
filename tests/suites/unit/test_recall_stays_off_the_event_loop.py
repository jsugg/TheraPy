"""No coroutine asks for memory recall itself, and a bounded recall stays bounded.

Recall is a blocking request to the shared inference service (`f09a4f1`), which
orders it behind live speech, so a coroutine that asks for it directly holds its
event loop for as long as the service makes it wait — up to 120 s, as e2e shard
16 measured on main's loop. Every caller hands it to a thread instead (lead
decision, S1 fix). The guard reads the source: a call to a recall entry point
made in a coroutine's own body, rather than passed to `run_in_thread`, is a
loop that will stall.

Symbols this fix adds are imported inside the tests that need them, so each
test reds on its own before the fix instead of the module failing to collect.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pytest

#: The blocking ways into recall: assembling a turn's memory, embedding, and the
#: research index, which embeds what it ingests and what it is asked.
RECALL_ENTRY_POINTS = frozenset(
    {
        "assemble",
        "embed_query",
        "embed_documents",
        "ingest_bytes",
        "reindex",
        "grounding_context",
        "psychoeducation",
    }
)


def _own_calls(function: ast.AsyncFunctionDef) -> list[ast.Call]:
    """Calls in the coroutine's own body; nested functions run where they are sent."""
    calls: list[ast.Call] = []
    pending: list[ast.AST] = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        if isinstance(node, ast.Call):
            calls.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return calls


def _recall_asked_on_a_loop(source_root: Path) -> list[str]:
    found: list[str] = []
    for path in sorted(source_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            for call in _own_calls(node):
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr in RECALL_ENTRY_POINTS
                ):
                    found.append(
                        f"{path.relative_to(source_root.parent.parent)}:{call.lineno}"
                        f" {node.name} calls .{call.func.attr}()"
                    )
    return sorted(found)


def test_no_coroutine_asks_for_recall_on_its_own_loop(repo_root: Path) -> None:
    """(d) The caller audit, kept: every recall goes through a thread.

    Mutation: let the text turn assemble its memory inline again -> RED.
    """
    found = _recall_asked_on_a_loop(repo_root / "src" / "therapy")

    assert found == [], "recall asked on an event loop:\n" + "\n".join(found)


def test_the_guard_sees_a_recall_asked_inline_and_not_one_handed_to_a_thread(
    tmp_path: Path,
) -> None:
    """The guard's own two cases, so a silent guard is never read as a clean tree."""
    package = tmp_path / "src" / "therapy"
    package.mkdir(parents=True)
    (package / "turns.py").write_text(
        "async def inline(context, text):\n"
        "    return context.assemble(text, 's')\n"
        "async def handed_off(context, text):\n"
        "    return await run_in_thread(REALTIME, context.assemble, text, 's')\n"
        "async def nested(context, text):\n"
        "    def later():\n"
        "        return context.assemble(text, 's')\n"
        "    return later\n",
        encoding="utf-8",
    )

    assert _recall_asked_on_a_loop(package) == [
        "src/therapy/turns.py:2 inline calls .assemble()"
    ]


def test_a_bounded_recall_asks_the_service_for_no_more_than_its_time_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(3) The bound reaches the request itself, so a thread never outlives it.

    Mutation: ignore the bound and ask with the backend's own 120 s -> RED.
    """
    from therapy.inference import recall
    from therapy.knowledge.embeddings import (
        MODEL_DIMENSION,
        InferenceEmbeddingBackend,
        recall_deadline,
        recall_priority,
    )

    asked: list[tuple[str, float]] = []

    def embed(
        socket_path: str,
        *,
        kind: str,
        texts: list[str],
        priority: str,
        deadline_s: float,
    ) -> np.ndarray:
        del socket_path, kind
        asked.append((priority, deadline_s))
        return np.ones((len(texts), MODEL_DIMENSION), dtype=np.float32)

    monkeypatch.setattr(recall, "embed", embed)
    backend = InferenceEmbeddingBackend("/nowhere.sock", deadline_s=120.0)

    with recall_priority("live_recall"), recall_deadline(0.5):
        backend.embed_query("the garden")

    [(priority, deadline_s)] = asked
    assert priority == "live_recall"
    assert 0 < deadline_s <= 0.5


def test_a_recall_whose_time_is_up_is_unavailable_without_asking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.inference import recall
    from therapy.inference.client import InferenceUnavailable
    from therapy.knowledge.embeddings import InferenceEmbeddingBackend, recall_deadline

    asked: list[str] = []

    def embed(socket_path: str, **request: object) -> None:
        del request
        asked.append(socket_path)

    monkeypatch.setattr(recall, "embed", embed)
    backend = InferenceEmbeddingBackend("/nowhere.sock", deadline_s=120.0)

    with recall_deadline(0.01):
        time.sleep(0.05)
        with pytest.raises(InferenceUnavailable, match="deadline"):
            backend.embed_query("the garden")

    assert asked == []
