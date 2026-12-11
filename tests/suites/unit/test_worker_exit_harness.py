"""Record the worker's exit before the parent's polling can add latency."""

import asyncio
from collections.abc import Callable

import pytest

from tests.suites.integration import (
    test_a_worker_whose_main_is_gone_exits_without_writing as scenario,
)


def test_parent_poll_delay_does_not_change_the_worker_exit_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    to_thread = asyncio.to_thread
    delayed_results: list[object] = []

    async def delayed_result[T](
        function: Callable[..., T], /, *args: object, **kwargs: object,
    ) -> T:
        result = await to_thread(function, *args, **kwargs)
        if function is getattr(scenario, "_observed_exit", None):
            delayed_results.append(result)
            await asyncio.sleep(0.75)
        return result

    monkeypatch.setattr(asyncio, "to_thread", delayed_result)
    scenario.test_a_worker_whose_stdout_has_stopped_still_exits_by_the_bound()
    assert len(delayed_results) == 1, "the parent-consumption delay did not run once"


def test_a_delay_before_actual_child_death_fails_the_two_second_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delayed_exit = """
import os, time
exit_without_delay = os._exit

def exit_late(code):
    time.sleep(1.0)
    exit_without_delay(code)

os._exit = exit_late
"""
    monkeypatch.setattr(
        scenario, "_STDOUT_STOPS",
        delayed_exit + scenario._STDOUT_STOPS,  # pyright: ignore[reportPrivateUsage]
    )
    with pytest.raises(AssertionError, match="outlived main by more than 2 s"):
        scenario.test_a_worker_whose_stdout_has_stopped_still_exits_by_the_bound()
