"""A conversation worker's warm-up without its models, for the integration lane.

Honoured only with `THERAPY_ENVIRONMENT=test` (`voice/workers/service.py`). Two
switches, each naming one slot by its index:

* `THERAPY_WORKER_FIXTURE_FAIL_INDEX`: that slot's warm-up fails, every time;
* `THERAPY_WORKER_FIXTURE_HOLD_INDEX`: that slot's warm-up waits until the file
  `THERAPY_WORKER_FIXTURE_RELEASE_PATH` exists, so a test can hold one worker
  in its warm-up while the others are warm.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

#: Longer than any test waits on a held worker; it never holds a lane hostage.
_HOLD_LIMIT_S = 30.0


def create_warmup() -> Callable[[int], dict[str, float]]:
    """A warm-up that loads nothing and reports one check."""

    def warm(index: int) -> dict[str, float]:
        if os.environ.get("THERAPY_WORKER_FIXTURE_FAIL_INDEX") == str(index):
            raise RuntimeError("this slot's stand-in warm-up fails on purpose")
        if os.environ.get("THERAPY_WORKER_FIXTURE_HOLD_INDEX") == str(index):
            release = Path(os.environ["THERAPY_WORKER_FIXTURE_RELEASE_PATH"])
            deadline = time.monotonic() + _HOLD_LIMIT_S
            while not release.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
        return {"stand_in": 0.0}

    return warm


def create_finalizer_warmup() -> Callable[[int], dict[str, float]]:
    """Warm the closing worker's real imports and stores before arbitration."""

    def warm(index: int) -> dict[str, float]:
        del index
        started = time.monotonic()
        from therapy.integrations.pipecat import pipeline
        from therapy.observability.telemetry import outbound_tls_context

        pipeline.finalizer_stores()
        # Production warms this before readiness too (service._WARMUP).
        outbound_tls_context()
        return {"finalizer": (time.monotonic() - started) * 1000}

    return warm
