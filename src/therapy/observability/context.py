"""Trace/interaction correlation context.

Framework-free: W3C-shaped trace/span IDs are generated locally with
`secrets` so journal correlation NEVER depends on an exporter or remote
backend being up. When the OTel SDK is recording, the live span's ids are used
instead — the shape is identical, and only the span's are resolvable in a
backend, so they win. Local ids are the fallback, not a parallel
truth; that they were ever a parallel truth is what left logs and traces
almost entirely uncorrelated.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


def new_trace_id() -> str:
    """128-bit lowercase hex, never all-zero (W3C trace-id shape)."""
    while True:
        value = secrets.token_hex(16)
        if value != "0" * 32:
            return value


def new_span_id() -> str:
    """64-bit lowercase hex, never all-zero (W3C span-id shape)."""
    while True:
        value = secrets.token_hex(8)
        if value != "0" * 16:
            return value


def new_interaction_id() -> str:
    """Unique per provider attempt."""
    return f"itx-{secrets.token_hex(12)}"


@dataclass(frozen=True, slots=True)
class TraceContext:
    """One correlation scope shared by both planes."""

    trace_id: str
    span_id: str

    def child(self) -> TraceContext:
        return TraceContext(trace_id=self.trace_id, span_id=new_span_id())


_current: ContextVar[TraceContext | None] = ContextVar(
    "therapy_trace_context", default=None
)
_current_interaction: ContextVar[str | None] = ContextVar(
    "therapy_interaction_id", default=None
)
type ReplyTimingCallback = Callable[[str, bool | None], None]
active_reply_timing: ContextVar[ReplyTimingCallback | None] = ContextVar(
    "therapy_reply_timing", default=None
)


@contextmanager
def reply_timing_scope(record: ReplyTimingCallback | None) -> Generator[None]:
    token = active_reply_timing.set(record)
    try:
        yield
    finally:
        active_reply_timing.reset(token)


def reply_milestone(stage: str) -> None:
    if (record := active_reply_timing.get()) is not None:
        record(stage, None)


def _recording_span() -> TraceContext | None:
    """The live OTel span's ids, when the SDK is active and recording.

    Imported inside the call because `telemetry` imports `logging`, which
    imports this module; at module scope that circle would not close.
    """
    from therapy.observability.telemetry import active_span_ids

    ids = active_span_ids()
    return None if ids is None else TraceContext(trace_id=ids[0], span_id=ids[1])


def current_trace_context() -> TraceContext:
    """The active context, minting a fresh root when none exists.

    A recording span outranks the contextvar, and both outrank minting.
    The order is what makes the id *true* rather than merely present: a
    minted root resolves to no trace in any backend, so a reader who follows
    one finds nothing and concludes the trace was dropped. Preferring the span
    means the ids name something a reader can actually open.

    The span is never written back to the contextvar. It changes as spans open
    and close, and a cached copy would outlive the span it came from — the
    stale value then shadowing every real span for the rest of the task, which
    is the bug this ordering exists to end.

    Not handled, because nothing here needs it: a `trace_scope()` adopting an
    inbound W3C traceparent does not become the parent of spans opened inside
    it, since `broad_span()` builds on the ambient OTel context and never reads
    this contextvar. TheraPy is single-user and receives no distributed traces.
    """
    span = _recording_span()
    if span is not None:
        return span
    context = _current.get()
    if context is None:
        context = TraceContext(trace_id=new_trace_id(), span_id=new_span_id())
        _current.set(context)
    return context


def active_trace_context() -> TraceContext | None:
    """The active context, without minting a root when there is none.

    Same precedence as `current_trace_context`, and the reason `emit_event()`
    can stamp a usable `trace_id` at all: this is the only thing it consults.
    """
    span = _recording_span()
    return span if span is not None else _current.get()


def current_interaction_id() -> str | None:
    return _current_interaction.get()


@contextmanager
def trace_scope(context: TraceContext | None = None):
    """Bind a trace context for the duration of a logical operation.

    Detached work (finalizers, scheduler batches) passes an explicit fresh
    root and records the parent as a LINK, never as a multi-hour parent
    span.
    """
    bound = context or TraceContext(trace_id=new_trace_id(), span_id=new_span_id())
    token = _current.set(bound)
    try:
        yield bound
    finally:
        _current.reset(token)


@contextmanager
def interaction_scope(interaction_id: str | None = None):
    """Bind the per-attempt interaction ID (one per provider attempt)."""
    bound = interaction_id or new_interaction_id()
    token = _current_interaction.set(bound)
    try:
        yield bound
    finally:
        _current_interaction.reset(token)
