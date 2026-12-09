"""Terminal deadline handling without real alarms, threads or file descriptors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Never

import pytest

from tests.utils import deadline
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S


def test_terminal_deadline_can_exit_while_stderr_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    armed: list[Callable[[], None]] = []
    events: list[str] = []

    class WorkerExit(BaseException):
        """Stand in for the non-returning process exit."""

    def exit_worker(status: int) -> Never:
        assert status == 1
        events.append("exit")
        raise WorkerExit

    class Timer:
        daemon: bool = False

        def __init__(
            self, seconds: float, callback: Callable[[int], Never], args: tuple[int]
        ) -> None:
            assert seconds == BROWSER_COMMAND_TIMEOUT_S
            self.fire: Callable[[], None] = lambda: callback(*args)

        def start(self) -> None:
            assert self.daemon
            events.append("arm")
            armed.append(self.fire)

    def reveal() -> None:
        events.append("reveal")

    def blocked_write(fd: int, data: bytes) -> Never:
        assert fd == 2
        assert b"wedged command" in data
        events.append("blocked write")
        if armed:
            armed[0]()
        raise AssertionError("no independent exit while the pipe is blocked")

    monkeypatch.setattr(deadline.threading, "Timer", Timer)
    monkeypatch.setattr(deadline.os, "_exit", exit_worker)
    monkeypatch.setattr(deadline.os, "write", blocked_write)
    monkeypatch.setattr(deadline, "_reveal_terminal", reveal)

    with pytest.raises(WorkerExit):
        deadline._abort_wedged_worker(deadline.DeadlineExpired(1, "wedged command"))  # pyright: ignore[reportPrivateUsage]

    assert events[:4] == ["arm", "reveal", "blocked write", "exit"]
