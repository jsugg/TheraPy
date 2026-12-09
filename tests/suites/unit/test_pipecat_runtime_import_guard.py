from __future__ import annotations

import ast
from pathlib import Path


def test_optional_pipecat_guard_is_scoped_to_the_vendor_test() -> None:
    source = Path("tests/suites/integration/test_pipecat_runtime.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    module_guards = [
        node
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "importorskip"
        and node.value.args
        and isinstance(node.value.args[0], ast.Constant)
        and node.value.args[0].value == "pipecat"
    ]
    vendor_test = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "test_real_pipecat_factory_maps_fields_redacts_and_suppresses_logs"
    )
    vendor_guards = [
        node
        for node in ast.walk(vendor_test)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "importorskip"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "pipecat"
    ]
    readiness_test = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "test_control_plane_readiness_send_failures_are_not_silenced"
    )

    assert not module_guards
    assert len(vendor_guards) == 1
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "importorskip"
        for node in ast.walk(readiness_test)
    )
