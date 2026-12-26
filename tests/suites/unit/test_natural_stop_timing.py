"""Unit tests for assert_natural_stop overdue-timer delay accounting."""

from __future__ import annotations

import pytest

from tests.suites.dom.natural_stop_timing import assert_natural_stop


def _base_timing(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "hide": 587.2,
        "stopCount": 1,
        "dueAfterHide": 247.0,
        "elapsed": 263.5,
        "longTasks": [],
        "trigger": {"type": "not-recorded", "at": 848.0},
        "order": {"callbackBeforeStop": True, "sameTask": True, "interveningTasks": 0},
        "timer": {
            "registered": 588.6,
            "delay": 245.6,
            "due": 834.2,
            "entered": None,
            "cleared": 850.6,
        },
    }
    base.update(overrides)
    return base


def test_overdue_timer_cleared_by_post_due_natural_notice_credits_machine_delay() -> None:
    # Exact CI failure case: timer was due at 834.2, sat overdue 13.8ms until
    # not-recorded ran at 848.0 and cleared it at 850.6, stopping in 2.7ms.
    assert_natural_stop(_base_timing(), {"stopCount": 1})


def test_premature_timer_cancellation_still_fails() -> None:
    timing = _base_timing(
        timer={"registered": 588.6, "delay": 245.6, "due": 834.2, "entered": None, "cleared": 700.0}
    )
    with pytest.raises(AssertionError, match="stopped too late"):
        assert_natural_stop(timing, {"stopCount": 1})


def test_slow_pre_due_handler_still_fails() -> None:
    timing = _base_timing(
        trigger={"type": "not-recorded", "at": 830.0},
        timer={"registered": 588.6, "delay": 245.6, "due": 834.2, "entered": None, "cleared": 850.6},
    )
    with pytest.raises(AssertionError, match="stopped too late"):
        assert_natural_stop(timing, {"stopCount": 1})


def test_uncancelled_unentered_timer_still_fails() -> None:
    timing = _base_timing(
        timer={"registered": 588.6, "delay": 245.6, "due": 834.2, "entered": None, "cleared": None}
    )
    with pytest.raises(AssertionError, match="stopped too late"):
        assert_natural_stop(timing, {"stopCount": 1})
