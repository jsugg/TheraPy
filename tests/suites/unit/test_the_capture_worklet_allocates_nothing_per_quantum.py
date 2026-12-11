"""The recorder does no allocation on the audio thread's per-quantum path.

`process()` runs every 8 ms on the audio rendering thread. Allocating there
(a fresh array per quantum, a growing batch list) hands that thread's garbage
collector work at render deadlines; a late render is how Chromium's capture
sink overruns and drops a 10 ms buffer of speech (spec Decisions 2026-10-29).
"""

from __future__ import annotations

import re
from pathlib import Path

_WORKLET = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "therapy"
    / "server"
    / "static"
    / "mic-capture-worklet.js"
)
_ALLOCATING = re.compile(r"\bnew\s+\w|\.push\(|\.slice\(|\.concat\(|\.map\(|\[\s*\]|\{\s*\}")


def _method_body(source: str, name: str) -> str:
    """Return the brace-balanced body of one class method."""
    start = re.search(rf"^\s*{name}\([^)]*\)\s*\{{", source, re.MULTILINE)
    assert start is not None, f"{name}() not found in the capture worklet"
    depth = 0
    for index in range(start.end() - 1, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start.end() : index]
    raise AssertionError(f"{name}() has unbalanced braces")


def test_the_capture_worklet_allocates_nothing_per_quantum() -> None:
    body = _method_body(_WORKLET.read_text(encoding="utf-8"), "process")
    code = "\n".join(line.split("//", 1)[0] for line in body.splitlines())

    assert not _ALLOCATING.findall(code), (
        f"process() allocates on the audio thread: {_ALLOCATING.findall(code)!r}"
    )
