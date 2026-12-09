"""Account for semantic decode progress, not executor or scheduler activity."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from threading import Lock
from typing import Final, Literal, Protocol

type DecodePhase = Literal["encode", "fallback", "segment"]
type DecodeExpiry = Literal["progress_unobserved_deadline", "total_attempt_budget"]

# Allow a failed service its existing bounded window to notify callers before exit.
WEDGED_NOTICE_S: Final = 2.0


def decode_request_budget_s(configured_deadline_s: float) -> float:
    """The caller's bound for one decode, including delivery of a verdict."""
    # Give admission and native execution separate shares of the former request deadline.
    return configured_deadline_s + configured_deadline_s + WEDGED_NOTICE_S


class DecodeMonitor:
    """One service, request and decoder invocation, shared by its thread and loop.

    A checkpoint is a capability for this invocation and one semantic position.
    The loop reads the latest observation when its timer fires; progress need
    not race the timer through the loop's ready queue.
    """

    def __init__(
        self,
        *,
        now: Callable[[], float],
        admission_deadline: float,
        quiet_s: float,
        attempt_s: float,
    ) -> None:
        self._now = now
        self._admission_deadline = admission_deadline
        self._quiet_s = quiet_s
        self._attempt_s = attempt_s
        self._lock = Lock()
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._admission_closed = False
        self._position: tuple[int, DecodePhase | None] = (0, None)
        self._next_sequence = 0
        self._progress_unobserved_deadline = 0.0

    def close_admission(self) -> bool:
        """Prevent a queued callback from entering; False if it already entered."""
        with self._lock:
            if self._started_at is not None:
                return False
            self._admission_closed = True
            return True

    def run[T](self, decoder: Callable[[], T], admitted: Callable[[], None]) -> T | None:
        """Enter on the executor thread, or refuse a callback admitted too late."""
        with self._lock:
            now = self._now()
            allowed = not self._admission_closed and now < self._admission_deadline
            if allowed:
                self._started_at = now
                self._progress_unobserved_deadline = now + self._quiet_s
        admitted()
        if not allowed:
            return None
        scope = _monitor.set(self)
        try:
            return decoder()
        finally:
            with self._lock:
                self._finished_at = self._now()
            _monitor.reset(scope)

    def checkpoint(self, phase: DecodePhase) -> Callable[[], None]:
        """Return a receipt for one completed native call or yielded segment."""
        self._next_sequence += 1
        sequence = self._next_sequence

        def completed() -> None:
            with self._lock:
                started = self._started_at
                now = self._now()
                if (
                    started is None
                    or self._finished_at is not None
                    or now >= min(self._progress_unobserved_deadline, started + self._attempt_s)
                    or sequence <= self._position[0]
                ):
                    return
                self._position = (sequence, phase)
                self._progress_unobserved_deadline = now + self._quiet_s

        return completed

    def budget(self) -> tuple[float, float, DecodeExpiry] | None:
        """Return start, remaining time and limiting budget, or None when settled."""
        with self._lock:
            started = self._started_at
            if started is None:
                return None
            total = started + self._attempt_s
            quiet = self._progress_unobserved_deadline
            deadline = min(total, quiet)
            finished = self._finished_at
            if finished is not None and finished < deadline:
                return None
            reason: DecodeExpiry = (
                "total_attempt_budget" if total <= quiet else "progress_unobserved_deadline"
            )
            return started, deadline - (self._now() if finished is None else finished), reason


_monitor: ContextVar[DecodeMonitor | None] = ContextVar("decode_monitor", default=None)


def _unwatched() -> None:
    """Complete a checkpoint in a decoder with no service watching it."""


def decode_checkpoint(phase: DecodePhase) -> Callable[[], None]:
    """Capture the current invocation's next semantic position before doing work."""
    monitor = _monitor.get()
    return _unwatched if monitor is None else monitor.checkpoint(phase)


class WhisperBackend(Protocol):
    """The native operations faster-whisper invokes on its backend."""

    def encode(self, *args: object, **kwargs: object) -> object: ...

    def generate(self, *args: object, **kwargs: object) -> object: ...

    def detect_language(self, encoder_output: object) -> list[list[tuple[str, float]]]: ...


class ObservedWhisperBackend:
    """See each successful encode and fallback without changing Whisper's policy."""

    def __init__(self, backend: WhisperBackend) -> None:
        self._backend = backend

    def __getattr__(self, name: str) -> object:
        return getattr(self._backend, name)

    def encode(self, *args: object, **kwargs: object) -> object:
        completed = decode_checkpoint("encode")
        output = self._backend.encode(*args, **kwargs)
        completed()
        return output

    def generate(self, *args: object, **kwargs: object) -> object:
        completed = decode_checkpoint("fallback")
        output = self._backend.generate(*args, **kwargs)
        completed()
        return output

    def detect_language(self, encoder_output: object) -> list[list[tuple[str, float]]]:
        # Reads an encoding already observed; it is not a decode phase of its own.
        return self._backend.detect_language(encoder_output)
