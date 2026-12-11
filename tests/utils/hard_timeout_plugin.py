"""End the test process when one node outlives a hard bound.

`faulthandler_timeout` only dumps stacks: a node that never returns (chain l,
2026-11-17) hangs its lane forever and no verdict is ever printed. Past
`hard_test_timeout` seconds this names the node, dumps every thread and exits
non-zero, so a serial lane fails and xdist reports the worker as crashed.
E2E nodes are left to their own runners' timeouts.
"""

from __future__ import annotations

import faulthandler
import math
import os
import sys
import threading
from collections.abc import Generator

import pytest
from _pytest.capture import CaptureManager

_INI = "hard_test_timeout"
_BOUND = pytest.StashKey[float]()
_DIAGNOSTICS_BOUND_S = 5.0


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        _INI,
        help="Seconds one node (setup, call and teardown) may run before the process is killed.",
        default="600",
    )


def pytest_configure(config: pytest.Config) -> None:
    raw = str(config.getini(_INI))
    try:
        bound = float(raw)
    except ValueError:
        bound = math.nan
    if not math.isfinite(bound) or bound <= 0:
        raise pytest.UsageError(f"hard_test_timeout must be finite and positive, got {raw!r}")
    config.stash[_BOUND] = bound


def _expire(config: pytest.Config, nodeid: str, bound: float) -> None:
    # A full, unread stderr pipe can block the writes below; exit regardless.
    backstop = threading.Timer(_DIAGNOSTICS_BOUND_S, os._exit, (1,))
    backstop.daemon = True
    backstop.start()
    try:
        # Capture holds fd 2 during a node; give the real stderr back before writing.
        capture = config.pluginmanager.getplugin("capturemanager")
        if isinstance(capture, CaptureManager):
            capture.suspend_global_capture(in_=False)
        os.write(2, f"\n=== HARD TEST TIMEOUT: {nodeid} ran past {bound:g}s ===\n".encode())
        stream = sys.__stderr__
        if stream is not None:
            faulthandler.dump_traceback(file=stream, all_threads=True)
            stream.flush()
    finally:
        os._exit(1)  # the diagnostics are best effort; ending the hang is not


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None]:
    timer: threading.Timer | None = None
    if item.get_closest_marker("e2e") is None:
        bound = item.config.stash[_BOUND]
        timer = threading.Timer(bound, _expire, args=(item.config, item.nodeid, bound))
        timer.daemon = True
        timer.start()
    try:
        yield
    finally:
        if timer is not None:
            timer.cancel()
