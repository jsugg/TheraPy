"""Scope a deferred-release fixture's observation clock to the delivery owner."""

import asyncio
import threading
import time


class DeparturePollClock:
    """Witness an owner-left poll while a fixture's release is parked."""

    def __init__(
        self, elapsed_s: float, release_entered: threading.Event,
        allow_release: threading.Event, inspected: asyncio.Event,
    ) -> None:
        self._elapsed_s = elapsed_s
        self._release_entered = release_entered
        self._allow_release = allow_release
        self._inspected = inspected

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)

    def monotonic(self) -> float:
        """Shift only the delivery task, signalling the actual parked poll."""
        now = time.monotonic()
        try:
            task = asyncio.current_task()
        except RuntimeError:
            return now
        if task is not None and task.get_name().startswith("voice-owner-left-delivery-"):
            # For the age case, the departure starts at virtual t=0 and U defers at t=100.
            origin_s = 100.0 if self._elapsed_s else 0.0
            if self._release_entered.is_set() and not self._allow_release.is_set():
                asyncio.get_running_loop().call_soon(self._inspected.set)
                return now + self._elapsed_s - origin_s
            if not self._release_entered.is_set():
                return now - origin_s
        return now
