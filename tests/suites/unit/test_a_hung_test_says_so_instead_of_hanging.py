"""A test that stops making progress has to say so, not sit there.

The end-to-end lane drives a real browser against a real server, and when the
server dies mid-test nothing in that lane notices: the browser goes on waiting
for a page that will never change, and the only thing anyone eventually sees is
a selector that timed out — which is true of a broken server, a broken client, a
broken assertion and a slow machine alike. The lane has no per-test deadline of
its own, so the first one to hang decides how long everybody waits.

This pins the deadline the lane arms around each test: a wall-clock limit that
fires in the test itself, names what it was waiting for, and leaves nothing armed
behind it.
"""

from __future__ import annotations

import time

import greenlet
import pytest

from tests.utils.deadline import fail_after


def test_a_test_that_stops_making_progress_is_failed_by_name() -> None:
    """The point: the failure has to name what it was waiting for.

    Every hang in this lane looks the same from the outside — something that
    was going to happen did not. The deadline is the only place that still
    knows which something it was, so it says so on the way out.
    """
    with pytest.raises(AssertionError, match="the companion's answer"):
        with fail_after(0.05, "the companion's answer"):
            time.sleep(2.0)


def test_a_test_that_finishes_leaves_no_deadline_armed_behind_it() -> None:
    """A deadline that outlives its test fails whichever one comes next."""
    with fail_after(0.05, "something that came back in time"):
        pass

    # Well past the deadline just released: if it were still armed, this is
    # where it would go off, and the test it would fail is this one.
    time.sleep(0.2)


def _wait_inside_a_wait() -> None:
    """A short wait that comes back, inside a longer one that does not."""
    with fail_after(0.3, "the outer wait"):
        with fail_after(0.05, "the inner wait"):
            pass
        time.sleep(2.0)


def test_deadlines_do_not_stack_on_each_other() -> None:
    """Nested waits restore the one outside them rather than disarming it."""
    with pytest.raises(AssertionError, match="the outer wait"):
        _wait_inside_a_wait()


def test_a_deadline_fails_the_greenlet_that_was_waiting_under_it() -> None:
    """The failure belongs to whoever entered the deadline, not to the root.

    Thrown to the root instead, the outer wait unwound while the inner one
    stayed suspended with its alarm bookkeeping half-restored, so a timer could
    go off later in whatever test ran next.
    """

    def waits() -> str:
        with pytest.raises(AssertionError, match="the inner wait"):
            with fail_after(0.05, "the inner wait"):
                time.sleep(2.0)
        return "failed where it waited"

    with fail_after(5.0, "the outer wait"):
        assert greenlet.greenlet(waits).switch() == "failed where it waited"
