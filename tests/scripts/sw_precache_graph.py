#!/usr/bin/env python3
"""List static JavaScript modules reachable from service worker entrypoints."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _skip_quoted(source: str, start: int) -> int:
    quote = source[start]
    index = start + 1
    while index < len(source):
        if source[index] == "\\":
            index += 2
        elif source[index] == quote:
            return index + 1
        else:
            index += 1
    return index


def _skip_template_expression(source: str, start: int) -> int:
    depth = 0
    index = start
    while index < len(source):
        if source.startswith("//", index):
            newline = source.find("\n", index + 2)
            index = len(source) if newline == -1 else newline + 1
        elif source.startswith("/*", index):
            close = source.find("*/", index + 2)
            index = len(source) if close == -1 else close + 2
        elif source[index] in "\"'":
            index = _skip_quoted(source, index)
        elif source[index] == "`":
            index = _skip_template(source, index)
        elif source[index] == "{":
            depth += 1
            index += 1
        elif source[index] == "}":
            if depth == 0:
                return index + 1
            depth -= 1
            index += 1
        else:
            index += 1
    return index


def _skip_template(source: str, start: int) -> int:
    index = start + 1
    while index < len(source):
        if source[index] == "\\":
            index += 2
        elif source[index] == "`":
            return index + 1
        elif source.startswith("${", index):
            index = _skip_template_expression(source, index + 2)
        else:
            index += 1
    return index


def _tokens(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    index = 0
    while index < len(source):
        char = source[index]
        if char.isspace():
            index += 1
        elif source.startswith("//", index):
            newline = source.find("\n", index + 2)
            index = len(source) if newline == -1 else newline + 1
        elif source.startswith("/*", index):
            close = source.find("*/", index + 2)
            index = len(source) if close == -1 else close + 2
        elif char in "\"'":
            end = _skip_quoted(source, index)
            tokens.append(("string", source[index + 1 : max(index + 1, end - 1)]))
            index = end
        elif char == "`":
            index = _skip_template(source, index)
        elif char.isalpha() or char in "_$":
            end = index + 1
            while end < len(source) and (source[end].isalnum() or source[end] in "_$"):
                end += 1
            tokens.append(("identifier", source[index:end]))
            index = end
        else:
            tokens.append(("punctuation", char))
            index += 1
    return tokens


def _module_imports(source: str) -> list[str]:
    tokens = _tokens(source)
    edges: list[str] = []
    for index, (kind, value) in enumerate(tokens):
        if kind != "identifier" or value not in {"import", "export"}:
            continue
        if index > 0 and tokens[index - 1] == ("punctuation", "."):
            continue
        cursor = index + 1
        if value == "import" and cursor < len(tokens):
            next_kind, next_value = tokens[cursor]
            if next_kind == "string":
                edges.append(next_value)
                continue
            if (next_kind, next_value) == ("punctuation", "("):
                continue
        while cursor < len(tokens) and tokens[cursor] != ("punctuation", ";"):
            if (
                tokens[cursor] == ("identifier", "from")
                and cursor + 1 < len(tokens)
                and tokens[cursor + 1][0] == "string"
            ):
                edges.append(tokens[cursor + 1][1])
                break
            cursor += 1
    return edges


class ImportGraphError(ValueError):
    """A module graph contains an unsupported or unavailable import."""


def reachable_modules(static_root: Path, entrypoints: list[str]) -> list[str]:
    """Return entrypoints and their static relative imports in stable DFS order."""
    root = static_root.resolve(strict=True)
    visited: set[Path] = set()
    result: list[str] = []

    def visit(module: Path, importer: str | None = None) -> None:
        resolved = module.resolve()
        if not resolved.is_relative_to(root):
            raise ImportGraphError(f"{importer or module}: module escapes static root: {module}")
        if not resolved.is_file():
            raise ImportGraphError(f"{importer or module}: missing module target {module}")
        if resolved in visited:
            return
        visited.add(resolved)
        relative = resolved.relative_to(root).as_posix()
        result.append(relative)
        source = resolved.read_text(encoding="utf-8")
        for specifier in _module_imports(source):
            if not specifier.startswith("."):
                raise ImportGraphError(f"{relative}: unsupported non-relative import {specifier!r}")
            target = resolved.parent / specifier
            visit(target, relative)

    for entrypoint in entrypoints:
        path = Path(entrypoint)
        if path.is_absolute():
            raise ImportGraphError(f"entrypoint must be relative to static root: {entrypoint}")
        visit(root / path)
    return result


def _check_service_worker(path: Path, modules: list[str]) -> None:
    source = path.read_text(encoding="utf-8")
    match = re.search(r"\bconst\s+SHELL\s*=\s*\[(.*?)\]\s*;", source, re.DOTALL)
    if match is None:
        raise ImportGraphError(f"{path}: could not find const SHELL array")
    cached = set(re.findall(r"[\"']/([^\"']+)[\"']", match.group(1)))
    missing = [module for module in modules if module not in cached]
    if missing:
        raise ImportGraphError(f"{path}: reachable modules absent from SHELL: {', '.join(missing)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--entry", action="append", required=True, dest="entrypoints")
    parser.add_argument("--check-sw", type=Path, help="require every reachable module in this sw.js SHELL")
    args = parser.parse_args()
    try:
        modules = reachable_modules(args.static_root, args.entrypoints)
        if args.check_sw is not None:
            _check_service_worker(args.check_sw, modules)
    except (OSError, ImportGraphError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(modules, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
