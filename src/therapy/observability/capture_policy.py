"""Content-free capture used by a request that opts out of payload capture."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from therapy.extensions import CapturePolicy

METADATA_LOGGER_NAME = "therapy.capture.metadata"
_METADATA_LOG = logging.getLogger(METADATA_LOGGER_NAME)


@dataclass(frozen=True, slots=True)
class MetadataCapture:
    policy: CapturePolicy
    policy_revision: str

    def record(self, outcome: str, started: float) -> None:
        envelope = self.policy.envelope(
            policy_revision=self.policy_revision,
            outcome=outcome,
            timing_ms=max(0, round((time.monotonic() - started) * 1000)),
        )
        _METADATA_LOG.info("%s", json.dumps(envelope, separators=(",", ":")))


active_metadata_capture: ContextVar[MetadataCapture | None] = ContextVar(
    "active_metadata_capture", default=None,
)


@contextmanager
def capture_scope(policy: CapturePolicy, policy_revision: str) -> Generator[None]:
    current = active_metadata_capture.get()
    selected = MetadataCapture(policy, policy_revision) if policy.metadata_only else current
    token = active_metadata_capture.set(selected)
    try:
        yield
    finally:
        active_metadata_capture.reset(token)


@contextmanager
def metadata_attempt(capture: MetadataCapture | None) -> Generator[None]:
    if capture is None:
        yield
        return
    started = time.monotonic()
    try:
        yield
    except BaseException as error:
        outcome = "error" if isinstance(error, Exception) else "cancelled"
        capture.record(outcome, started)
        raise
    else:
        capture.record("completed", started)
