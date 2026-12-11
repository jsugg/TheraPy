"""Logs and traces cannot be read together.

Reproduction gate: the first three and the last fail against the commit that
introduces them, and name the defect rather than the fix.

It was filed as "97 % of records carry no trace_id, because most logging
happens outside any span", and the voice spans were expected to fix it.
That diagnosis is wrong. Those spans landed, the voice path has them, and an owned
event emitted *inside* a working span still carries no `trace_id`.

The cause is a fork that was never joined. `context.py` keeps a ContextVar and
mints W3C-shaped ids into it locally, so correlation survives with no exporter
and no SDK — deliberate, and its module docstring says so. It then says the
SDK, when active, seeds those ids from the real span. Nothing ever did. So
there are two sources of trace identity that never consult each other:

- `active_trace_context()` / `current_trace_context()` read the ContextVar,
  which in production is written by exactly one thing — `current_trace_context`
  itself, lazily minting a **fresh random root**. `emit_event()` reads this.
- `telemetry.active_span_ids()` reads the live OTel span. `capture.py` reads
  this, and its comment calls it cross-plane correlation (audit H-01).

Two consequences, and the second is worse than the missing ids:

1. The planes disagree. For one operation the journal row carries the real
   span's trace and the broad log carries a fabricated one, so the join that
   H-01 describes silently produces nothing.
2. Fabricated ids are not merely absent — they are **wrong**. A minted root
   resolves to no trace in Tempo, so a reader following one finds an empty
   result and concludes the trace was dropped. `finalizer.py` passes such a
   root to `link_root()` as the parent of every detached finalization, which
   is the 18 `finalizer.artifact_failed` errors from the field report linking
   to a trigger that never existed.

The three in between are the inverse. Preferring the real span must not cost
the framework-free guarantee, must not reattach a deliberately detached root,
and must not turn the ContextVar into dead code.
"""

from __future__ import annotations

import json
import logging

from tests.utils.otel import tracing_enabled
from therapy.observability import telemetry
from therapy.observability.context import (
    TraceContext,
    active_trace_context,
    current_trace_context,
    trace_scope,
)
from therapy.observability.logging import emit_event


def test_the_active_context_ignores_the_span_it_is_inside() -> None:
    """The mechanism, asserted directly rather than through a log line.

    Inside a recording span there is exactly one right answer for "what trace
    am I in", and it is the span's. Anything else is invented.
    """
    with tracing_enabled():
        with telemetry.broad_span(
            "voice.stt_decode", component="voice", operation="stt"
        ):
            span_ids = telemetry.active_span_ids()
            assert span_ids is not None, "the span is not recording; nothing to compare"
            resolved = current_trace_context()

    assert resolved.trace_id == span_ids[0], (
        "inside a recording span, the trace context reports a different trace "
        f"({resolved.trace_id}) than the span it is running in ({span_ids[0]}); "
        "the id is not missing, it is fabricated"
    )


def test_both_planes_agree_on_the_trace_of_one_operation() -> None:
    """Audit H-01's cross-plane join, checked instead of assumed.

    `capture.py` resolves the restricted plane's trace from the live span;
    `emit_event()` resolves the broad plane's from the ContextVar. One
    operation, two answers, and the join between Tempo, the journal and Phoenix
    is only as good as their agreement.
    """
    with tracing_enabled():
        with telemetry.broad_span(
            "voice.finalize", component="voice", operation="title"
        ):
            restricted = telemetry.active_span_ids()
            broad = active_trace_context()

    assert restricted is not None
    assert broad is not None, (
        "the broad plane has no trace for an operation the restricted plane "
        f"records under {restricted[0]}"
    )
    assert broad.trace_id == restricted[0], (
        f"the same operation is journaled under trace {restricted[0]} and "
        f"logged under trace {broad.trace_id}; neither join finds the other"
    )


def test_a_detached_finalize_links_to_a_trigger_that_exists() -> None:
    """The field symptom, at its source.

    `finalizer.py` captures `current_trace_context()` as the parent and hands
    it to `link_root()`. With no scope bound — which is the production case —
    that call mints a root on the spot, so the link points at a trace that was
    never recorded. The finalization is traced, and unreachable from the
    session that triggered it.
    """
    with tracing_enabled():
        with telemetry.broad_span(
            "voice.connection", component="voice", operation="resume"
        ):
            trigger = telemetry.active_span_ids()
            # Exactly what `finalizer.py` does at the point of detaching.
            parent = current_trace_context()

    assert trigger is not None
    assert parent.trace_id == trigger[0], (
        f"the detached finalize trace links to parent {parent.trace_id}, which "
        f"no span ever recorded; its trigger was {trigger[0]}"
    )


def test_without_a_tracer_the_context_is_still_minted_and_stable() -> None:
    """Inverse: the framework-free guarantee is the reason this fork exists.

    With no SDK there is no span to read, and correlation still has to work —
    `context.py` generates W3C-shaped ids locally so the journal never depends
    on an exporter being up. Preferring the real span must not remove the
    fallback, and must not make it fresh on every call.
    """
    assert not telemetry.state().enabled, "this test needs the tracer off"
    first = current_trace_context()
    second = current_trace_context()
    assert first.trace_id == second.trace_id, (
        "the locally minted root changes between calls, so two records from "
        "one operation correlate to nothing and to each other least of all"
    )
    assert len(first.trace_id) == 32
    assert set(first.trace_id) <= set("0123456789abcdef")


def test_a_detached_root_is_not_reattached_to_its_trigger() -> None:
    """Inverse: over-correcting here would undo the plane separation.

    Detached work links to its trigger and must never become a child of it — a
    finalizer that outlives its session would otherwise hold a multi-hour span
    open. `link_root()` starts a fresh OTel context precisely so that stops
    happening; resolving the trace from the active span has to respect it.
    """
    with tracing_enabled():
        with telemetry.broad_span(
            "voice.connection", component="voice", operation="resume"
        ):
            trigger = telemetry.active_span_ids()
            assert trigger is not None
            with telemetry.link_root(
                "session.finalize",
                component="voice",
                operation="finalize",
                parent_trace_id=trigger[0],
                parent_span_id=trigger[1],
            ):
                detached = active_trace_context()

    assert detached is None or detached.trace_id != trigger[0], (
        "the detached finalize root reports its trigger's trace, so it is a "
        "child of the session it was built to outlive"
    )


def test_an_explicitly_bound_scope_is_used_when_nothing_is_recording() -> None:
    """Inverse: the ContextVar stays the fallback, not dead code.

    An explicit `trace_scope()` — how a caller adopts an inbound trace, and how
    the tests pin one — must still be what gets stamped when no span is open.
    """
    bound = TraceContext("a" * 32, "b" * 16)
    with trace_scope(bound):
        emit_event(
            "test.f10_explicit_scope",
            severity=logging.INFO,
            component="voice",
            operation="resume",
            outcome="success",
        )
        assert active_trace_context() is bound


def test_an_event_inside_a_span_is_readable_beside_its_trace() -> None:
    """What the finding is ultimately asking for, at the only seam that matters.

    Everything above is mechanism; this is the product of it. A record and the
    span it happened in have to name the same trace, or the two stores stay
    unjoinable no matter how many spans exist.
    """
    from tests.utils.broad_log import capture_broad_log

    with tracing_enabled(), capture_broad_log() as stream:
        with telemetry.broad_span(
            "voice.turn_boundary", component="voice", operation="turn"
        ):
            expected = telemetry.active_span_ids()
            emit_event(
                "test.f10_correlated",
                severity=logging.INFO,
                component="voice",
                operation="turn",
                outcome="success",
            )

    assert expected is not None
    records = [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if "test.f10_correlated" in line
    ]
    assert records, "the event was not emitted at all"
    assert records[0].get("trace_id") == expected[0], (
        f"the record names trace {records[0].get('trace_id')} and the span it "
        f"ran inside is {expected[0]}"
    )
