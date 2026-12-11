"""A deadline that interrupts a browser call leaves the browser usable.

The sync Playwright API waits by switching into a dispatcher greenlet that runs
the driver's event loop, so that is where SIGALRM almost always lands. Raised
there, `fail_after`'s failure killed the dispatcher, and every later call —
including the cleanup and teardown that follow the failure — spun forever at
full CPU instead of failing (`make test`, 2026-10-12: one worker wedged in
`CDPSession.detach` for 1.5 h).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from playwright.sync_api import Page

from tests.utils.deadline import fail_after


def test_a_deadline_that_interrupts_a_browser_call_leaves_the_browser_usable(
    load_ui: Callable[..., Page],
) -> None:
    page = load_ui()
    with (
        pytest.raises(AssertionError, match="a promise that never settles"),
        fail_after(0.5, "a promise that never settles"),
    ):
        page.evaluate("() => new Promise(() => {})")

    # Left pending, the abandoned call's completion would later hand control
    # back to this stack in the middle of whatever is waiting then — Playwright's
    # own shutdown included, which does not expect it.
    loop: asyncio.AbstractEventLoop = page._loop  # pyright: ignore[reportPrivateUsage]
    abandoned = [
        task
        for task in asyncio.all_tasks(loop)
        if hasattr(task, "__pw_stack__") and not task.done()
    ]
    assert abandoned == [], "the interrupted call is still pending"

    # A wedged driver spins rather than blocks, so this deadline still fires
    # and turns the hang into a failure.
    with fail_after(15, "a trivial evaluate after an interrupted one"):
        assert page.evaluate("() => 1 + 1") == 2
