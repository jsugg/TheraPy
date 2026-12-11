"""Offline, the v62 shell loads whole from the service worker's cache."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Final

import pytest

from tests.suites.dom.test_mstp_capture_backend import STATIC

pytestmark = pytest.mark.dom

_BOOTSTRAP: Final = "/capture-v62/bootstrap.js"
#: The service worker's own script: the browser fetches it past the worker to check for updates.
_NEVER_CACHED: Final = frozenset({"/sw.js"})
#: Every way a v62 module names another file it loads: imports, `new URL(..., import.meta.url)`
#: (workers), `loadClassic(...)` (classic scripts), the worklet's fetched sources, and absolute
#: paths handed to `fetch`, `Worker` or `addModule`.
_REFERENCE: Final = re.compile(r"""["'`]((?:\.{1,2}/|/)[\w./-]+\.js)["'`]""")


def _shell() -> set[str]:
    service_worker = (STATIC / "sw.js").read_text(encoding="utf-8")
    match = re.search(r"const SHELL = \[(.*?)\];", service_worker, re.S)
    assert match is not None
    urls = re.findall(r"[\"'](/[^\"']*)[\"']", match.group(1))
    unique_urls = set(urls)
    assert len(urls) == len(unique_urls), "sw.js SHELL contains duplicate precache URLs"
    return unique_urls


def _resolve(module: str, reference: str) -> str:
    if reference.startswith("/"):
        return reference
    parts: list[str] = []
    for part in (PurePosixPath(module).parent / reference).parts[1:]:
        if part == "..":
            parts.pop()
        elif part != ".":
            parts.append(part)
    return "/" + "/".join(parts)


def _closure() -> set[str]:
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    pending = re.findall(r'<script[^>]*\bsrc="(/[^"]+\.js)"', index)
    assert _BOOTSTRAP in pending, "the shell does not load the v62 bootstrap"
    seen: set[str] = set()
    while pending:
        module = pending.pop()
        if module in seen or module in _NEVER_CACHED:
            continue
        seen.add(module)
        path = STATIC / module.lstrip("/")
        assert path.is_file(), f"{module} is referenced but does not exist"
        if module.startswith("/capture-v62/"):
            source = path.read_text(encoding="utf-8")
            pending.extend(_resolve(module, ref) for ref in _REFERENCE.findall(source))
    return seen


def test_every_script_the_v62_shell_can_load_is_precached() -> None:
    closure = _closure()
    assert {
        "/capture-v62/mic-capture-worker.js", "/capture-v62/capture-core.js",
        "/capture-v62/capture-page-host.js", "/capture-v62/render-worklet.js",
        "/capture-v62/render-batcher.js", "/capture-v62/app.js",
        "/capture-v62/worklet-dock.js", "/capture-v61/mic-capture-pcm.js",
        "/ui/answer-ownership.js",
    } <= closure, "the walk missed a module the v62 shell is known to load"
    missing = sorted(closure - _shell())
    assert not missing, f"not precached, so offline these fail to load: {missing}"
