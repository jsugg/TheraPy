"""Deployment guard loaded independently of the selected application image."""

from __future__ import annotations

import ast
import os
import runpy
import sys
from collections.abc import Callable
from pathlib import Path

TARGET_FORMAT_SOURCE = Path("/app/src/therapy/control_format.py")


def _selected_format() -> int:
    try:
        with TARGET_FORMAT_SOURCE.open("rb") as source:
            raw = source.read(65537)
        if len(raw) > 65536:
            return 0
        tree = ast.parse(raw)
    except (OSError, SyntaxError, UnicodeError):
        return 0
    declarations = [node.value.value for node in tree.body
                    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "SUPPORTED_CONTROL_FORMAT" for target in node.targets)
                    and isinstance(node.value, ast.Constant)]
    if len(declarations) != 1 or type(declarations[0]) is not int or declarations[0] < 0:
        return 0
    return declarations[0]


def main(
    command: list[str] | None = None,
    *,
    data_dir: Path | None = None,
    guard_path: Path | None = None,
    execute: Callable[[str, list[str]], object] = os.execvp,
) -> object:
    arguments = sys.argv[1:] if command is None else command
    if not arguments:
        raise ValueError("A supervised command is required")
    guard = runpy.run_path(str(guard_path or Path(__file__).with_name("control_format.py")))
    guard["check_compatibility"](data_dir, supported=_selected_format())
    return execute(arguments[0], arguments)


if __name__ == "__main__":
    main()
