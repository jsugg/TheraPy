"""A conversation worker whose interpreter is held in its own teardown.

Honoured only with `THERAPY_ENVIRONMENT=test` (`voice/workers/service.py`). The
warm-up loads nothing and leaves one object in this module. An interpreter that
finalizes stops its daemon threads first and then clears every module; clearing
this one frees that object, which waits for one byte on the FIFO named by
`THERAPY_WORKER_FIXTURE_TEARDOWN_FIFO`. A worker that returns into its
interpreter's teardown therefore stays there until a test lets it go.
"""

from __future__ import annotations

import os
from collections.abc import Callable

TEARDOWN_FIFO_ENV = "THERAPY_WORKER_FIXTURE_TEARDOWN_FIFO"


class _HeldAtTeardown:
    def __init__(self, fifo: str) -> None:
        self._fifo = fifo
        # Bound now: this module's own names are cleared before `__del__` runs.
        self._open, self._read, self._flags = os.open, os.read, os.O_RDONLY

    def __del__(self) -> None:
        self._read(self._open(self._fifo, self._flags), 1)


_held: _HeldAtTeardown | None = None


def create_warmup() -> Callable[[int], dict[str, float]]:
    """A warm-up that loads nothing, in a process whose teardown will be held."""
    global _held
    _held = _HeldAtTeardown(os.environ[TEARDOWN_FIFO_ENV])

    def warm(index: int) -> dict[str, float]:
        del index
        return {"stand_in": 0.0}

    return warm
