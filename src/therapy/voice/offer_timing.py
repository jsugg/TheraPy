"""Correlate one offer across main, its snapshot thread and the worker."""

import os
import re
import time
from contextvars import ContextVar
from typing import Literal

from therapy.observability.context import TraceContext, new_span_id
from therapy.observability.logging import emit_event

type OfferPhase = Literal[
    "snapshot_submitted",
    "snapshot_entered",
    "snapshot_exited",
    "worker_received",
    "signaling_complete",
    "handler_complete",
    "response_started",
    "response_complete",
]

OFFER_TRACE_HEADER = "x-therapy-offer-trace"
offer_trace: ContextVar[str | None] = ContextVar("offer_trace", default=None)
# The existing trace generator uses the W3C 128-bit identifier.
_TRACE_ID = re.compile(r"[0-9a-f]{32}")


def control_offer_trace(value: object) -> str | None:
    """Accept only a generated trace id from the validated control command."""
    if isinstance(value, str) and _TRACE_ID.fullmatch(value) and int(value, 16):
        return value
    return None


def stamp_offer(
    phase: OfferPhase,
    *,
    trace: str | None = None,
    duration_ms: float | None = None,
    phase_ms: str | None = None,
) -> None:
    """Record a causal boundary; never mix timestamps from different processes."""
    trace_id = trace if trace is not None else offer_trace.get()
    if trace_id is None:
        return
    at = time.monotonic_ns()
    emit_event(
        "voice.offer_timing",
        component="voice",
        operation=phase,
        outcome="observed",
        monotonic_ns=at,
        pid=os.getpid() if phase == "worker_received" else None,
        duration_ms=duration_ms,
        phase_ms=phase_ms,
        trace_context=TraceContext(trace_id, new_span_id()),
    )
