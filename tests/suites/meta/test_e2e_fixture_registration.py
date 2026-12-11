from __future__ import annotations

import ast
from pathlib import Path


def test_e2e_conftest_exposes_resource_arm(repo_root: Path) -> None:
    path = repo_root / "tests" / "suites" / "e2e" / "conftest.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "tests.fixtures.resource_arm"
        and any(alias.name == "resource_arm" for alias in node.names)
        for node in tree.body
    )
