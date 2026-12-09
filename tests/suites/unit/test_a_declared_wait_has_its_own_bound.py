"""A wait longer than the alarm around it says so, and is bounded by its own bound.

The end-to-end lane fails a call that hangs after 420 s. A carrier's H7, or the
wait for a reply to be observed, can legitimately take longer: such a wait
declares its own bound. Inside it the call's alarm is paused; after it the
alarm is back with the time it had left, and so is the deadline published to
the lane's supervisor.
"""

from __future__ import annotations

import signal
import time
from pathlib import Path

import pytest

from tests.scripts.e2e_process_state import (
    STATE_ENV,
    publish_deadline,
    published_deadline,
)
from tests.utils.deadline import DeadlineExpired, declared_wait, fail_after


def _a_wait_past_its_bound() -> None:
    with declared_wait(0.1, "the long wait"):
        time.sleep(2.0)


def test_a_declared_wait_past_its_own_bound_is_failed_by_its_name() -> None:
    with fail_after(5.0, "the call"):
        with pytest.raises(DeadlineExpired, match=r"waited 0\.1s for the long wait"):
            _a_wait_past_its_bound()


def _a_long_wait_then_a_hang(left: list[float]) -> None:
    with fail_after(0.2, "the call"):
        with declared_wait(2.0, "the long wait"):
            time.sleep(0.6)
        left.append(signal.getitimer(signal.ITIMER_REAL)[0])
        time.sleep(2.0)


def test_a_declared_wait_longer_than_the_call_alarm_is_not_failed_by_it() -> None:
    left: list[float] = []
    with pytest.raises(DeadlineExpired, match=r"waited 0\.2s for the call"):
        _a_long_wait_then_a_hang(left)
    assert 0.1 < left[0] <= 0.2, f"the call's alarm came back with {left[0]}s"


def _a_hang_inside_a_declared_wait() -> None:
    with fail_after(0.1, "the call"):
        with declared_wait(0.3, "the long wait"):
            time.sleep(30.0)


def test_a_hang_inside_a_declared_wait_is_caught_by_its_bound_not_the_call() -> None:
    with pytest.raises(DeadlineExpired, match=r"waited 0\.3s for the long wait"):
        _a_hang_inside_a_declared_wait()


def test_the_published_deadline_is_the_waits_then_the_calls_with_its_time_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(STATE_ENV, str(tmp_path))
    publish_deadline(100.0, "the call")
    with declared_wait(5.0, "the long wait"):
        during = published_deadline()
        time.sleep(1.0)
    after = published_deadline()
    assert during is not None
    assert after is not None
    assert during[1] == "the long wait", during
    assert during[0] - time.monotonic() > 5.0, during
    assert after[1] == "the call", after
    assert after[0] - time.monotonic() > 99.5, after
