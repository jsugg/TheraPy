"""The voice retry witness must diagnose storage starvation, not race its poll."""

from __future__ import annotations

import ast
from pathlib import Path


def _witness() -> ast.FunctionDef:
    """Read the witness without importing its runtime dependencies."""
    source = Path(__file__).resolve().parents[1] / "integration/test_voice_turn_pipeline.py"
    tree = ast.parse(source.read_text())
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "test_fresh_missing_audio_retries_canonical_text_until_audio_exists"
    )


def test_the_storage_gate_outlives_its_polling_observer() -> None:
    witness = _witness()
    waits = [
        node for node in ast.walk(witness)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "wait_for" and ast.unparse(node.args[0]) == "later_stored.wait()"
    ]
    assert len(waits) == 1
    gate = waits[0].args[1]
    deadlines = [
        node.value.right for node in ast.walk(witness)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.BinOp)
        and any(isinstance(target, ast.Name) and target.id == "deadline" for target in node.targets)
    ]
    assert len(deadlines) == 1
    poll = deadlines[0]
    assert isinstance(gate, ast.Constant)
    assert isinstance(gate.value, float)
    assert isinstance(poll, ast.Constant)
    assert isinstance(poll.value, float)
    assert gate.value > poll.value, "storage gate competes with the observer's poll deadline"


def test_the_storage_gate_names_its_own_timeout() -> None:
    handlers = [
        node for node in ast.walk(_witness())
        if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Name)
        and node.type.id == "TimeoutError"
    ]
    assert len(handlers) == 1, "storage gate timeout has no distinct diagnostic"
    failures = [node for node in ast.walk(handlers[0]) if isinstance(node, ast.Raise)]
    assert len(failures) == 1
    error = failures[0].exc
    assert isinstance(error, ast.Call)
    assert isinstance(error.func, ast.Name)
    assert error.func.id == "AssertionError"
    assert "later turn storage gate timed out" in ast.unparse(error)
