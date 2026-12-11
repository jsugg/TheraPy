"""Static contracts for the dependency-neutral capture-boundary probe carrier."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
from pathlib import Path
from typing import Final

_PROBE_NAME: Final = "CAPTURE_BOUNDARY_PROBE"
_UTILITY_MODULE: Final = "tests.utils.capture_boundary_probe"
_DOM_MODULE: Final = "tests.suites.dom.test_exact_capture_source_boundary"
_OBSERVER_MODULE: Final = "tests.suites.dom.capture_boundary_observer"
_LEDGER_MODULE: Final = "tests.utils.capture_boundary_ledger"
_DOM_PROBE_NAME: Final = "DOM_CAPTURE_BOUNDARY_PROBE"
_DOM_PATH: Final = Path("tests/suites/dom/test_exact_capture_source_boundary.py")
# Registered from the pre-extraction DOM literal (15,781 UTF-8 bytes), then
# re-registered when it learned to observe the track-processor producer
# (22,061 UTF-8 bytes) and to keep each run's start report and the stimulus's
# start frame (22,580 UTF-8 bytes): the hash moves only with the probe's content.
_EXPECTED_PROBE_SHA256: Final = (
    "aa5d3288e333240fa607e899416e36209fd64e60f4ed1c63a8aee778970d870e"
)


def _sha256_utf8(value: str) -> str:
    """Return the SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _assigned_string_literals(tree: ast.Module, name: str) -> list[str]:
    """Return top-level string literals assigned to a named constant."""
    values: list[str] = []
    for node in tree.body:
        targets: list[ast.expr]
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        else:
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            continue
        assert value is not None
        literal = ast.literal_eval(value)
        assert isinstance(literal, str)
        values.append(literal)
    return values


def _suite_dependencies(tree: ast.Module) -> set[str]:
    """Return imported modules rooted in ``tests.suites``."""
    dependencies: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            dependencies.update(
                alias.name
                for alias in node.names
                if alias.name == "tests.suites"
                or alias.name.startswith("tests.suites.")
            )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module == "tests.suites" or node.module.startswith("tests.suites."):
                dependencies.add(node.module)
    return dependencies


def test_utility_probe_preserves_registered_utf8_bytes() -> None:
    """Extraction preserves every registered probe byte."""
    spec = importlib.util.find_spec(_UTILITY_MODULE)
    assert spec is not None, f"missing {_UTILITY_MODULE}"
    utility = importlib.import_module(_UTILITY_MODULE)
    probe: object = getattr(utility, _PROBE_NAME)

    assert isinstance(probe, str)
    assert _sha256_utf8(probe) == _EXPECTED_PROBE_SHA256


def test_dom_module_reexports_the_same_probe_object() -> None:
    """Existing DOM consumers retain one identity-preserving public carrier."""
    spec = importlib.util.find_spec(_UTILITY_MODULE)
    assert spec is not None, f"missing {_UTILITY_MODULE}"
    utility = importlib.import_module(_UTILITY_MODULE)
    dom = importlib.import_module(_DOM_MODULE)

    assert getattr(dom, _PROBE_NAME) is getattr(utility, _PROBE_NAME)


def test_the_dom_carrier_adds_only_the_ledger_worker_and_render_source() -> None:
    """The DOM carrier reuses the shared observer with both v62 hooks inserted."""
    utility = importlib.import_module(_UTILITY_MODULE)
    observer = importlib.import_module(_OBSERVER_MODULE)
    ledger = importlib.import_module(_LEDGER_MODULE)
    adapted = getattr(observer, _DOM_PROBE_NAME)

    assert adapted is ledger.LEDGER_CAPTURE_BOUNDARY_PROBE
    assert adapted != getattr(utility, _PROBE_NAME)
    assert adapted.replace(ledger._LEDGER_WORKER, "", 1).replace(
        ledger._RENDER_SOURCE, "", 1
    ) == getattr(utility, _PROBE_NAME)


def test_utility_owns_literal_without_suite_dependencies() -> None:
    """The neutral utility owns the literal without depending on a test suite."""
    spec = importlib.util.find_spec(_UTILITY_MODULE)
    assert spec is not None, f"missing {_UTILITY_MODULE}"
    assert spec.origin is not None, f"{_UTILITY_MODULE} has no source origin"
    source = Path(spec.origin).read_text(encoding="utf-8")
    tree = ast.parse(source)
    literals = _assigned_string_literals(tree, _PROBE_NAME)

    assert len(literals) == 1, literals
    assert _sha256_utf8(literals[0]) == _EXPECTED_PROBE_SHA256
    assert not _suite_dependencies(tree)


def test_dom_module_does_not_retain_duplicate_probe_literal() -> None:
    """The DOM re-export has no second inline copy of the registered probe."""
    source = _DOM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    probe_reexports = [
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == _UTILITY_MODULE
        for alias in node.names
        if alias.name == _PROBE_NAME
    ]
    matching_literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _sha256_utf8(node.value) == _EXPECTED_PROBE_SHA256
    ]

    assert tree.body
    assert probe_reexports == [_PROBE_NAME]
    assert not _assigned_string_literals(tree, _PROBE_NAME)
    assert not matching_literals
