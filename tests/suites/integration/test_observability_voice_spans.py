"""The voice path has no spans.

Reproduction gate: these fail against the commit that introduces them, and name the
defect rather than the fix.

`start_as_current_span` appears in exactly one module — `observability/
telemetry.py`, which defines the helper — and every call site that uses it is
HTTP, LLM or retrieval. The voice path has six `emit_event()` calls and **zero
spans**, so an STT decode, a turn boundary, a data-channel message, a
reconnection and a session finalization all happen outside any trace.

Two consequences, and the second is the expensive one:

1. There is nowhere for a failure to attach. The field report's 18
   `finalizer.artifact_failed` errors have no trace to sit in, so "what else
   was happening when finalization failed" has no answer.
2. **This is most of the correlation gap.** `emit_event()` already reads
   `active_trace_context()`
   and stamps `trace_id`/`span_id` when there is one. 223 of 7 829 records
   carried them — not because the plumbing is missing, but because almost
   nothing on this path runs inside a span. Spans here correlate those records
   for free.

The manifest is the durable half. `LLM_BOUNDARY_MANIFEST` already forces a new
LLM call site to be classified before it can ship; the voice path — the one the
owner's complaints actually live on — has no equivalent, which is why it could
reach production uninstrumented without any gate noticing.
"""

from __future__ import annotations

import logging

import pytest

from tests.utils.otel import tracing_enabled
from therapy.observability import telemetry
from therapy.observability.logging import emit_event

# One test here resolves a declared voice stage to a real module, and that module
# is pipecat-backed; the marker routes the file to the container half.
pytestmark = pytest.mark.needs_pipecat


def test_the_voice_path_declares_the_stages_it_must_trace() -> None:
    """The durable half: nothing forces a voice stage to be classified.

    Asserted before any span exists, because the manifest is what stops the
    next stage from shipping dark — the same job `LLM_BOUNDARY_MANIFEST` does
    for LLM call sites. The five names are the filed list.
    """
    from therapy.observability import model

    manifest = getattr(model, "VOICE_STAGE_MANIFEST", None)
    assert manifest is not None, (
        "there is no VOICE_STAGE_MANIFEST, so a new voice stage can ship with "
        "no span and no test will notice — which is how the whole path came to "
        "have none"
    )
    assert {stage.name for stage in manifest} >= {
        "voice.stt_decode",
        "voice.turn_boundary",
        "voice.data_channel",
        "voice.connection",
        "voice.finalize",
    }


def test_every_declared_voice_stage_names_a_real_module() -> None:
    """A manifest that drifts from the code is worse than none.

    It reads as coverage while asserting nothing, so the entry has to resolve
    to an importable module and a component this repo actually emits under.
    """
    import importlib

    from therapy.observability import model

    manifest = getattr(model, "VOICE_STAGE_MANIFEST", ())
    assert manifest, "no manifest to check"
    for stage in manifest:
        assert stage.component == "voice", (
            f"{stage.name} is declared under component {stage.component!r}; the "
            "voice path emits everything under 'voice'"
        )
        importlib.import_module(stage.module)


def test_a_failing_voice_stage_leaves_a_trace_to_read() -> None:
    """The field symptom: 18 finalization errors with nowhere to sit.

    A span that swallows its failure is worse than no span — it reports a clean
    trace over a broken operation. So the assertion is on the *error* path, not
    the happy one.
    """
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    with tracing_enabled() as exporter:
        assert isinstance(exporter, InMemorySpanExporter)
        with pytest.raises(RuntimeError, match="artifact"):
            with telemetry.broad_span(
                "voice.finalize", component="voice", operation="artifact"
            ):
                raise RuntimeError("artifact write failed")

    recorded = [s for s in exporter.get_finished_spans() if s.name == "voice.finalize"]
    assert recorded, "the failing stage produced no span at all"
    assert recorded[0].status.status_code.name == "ERROR", (
        f"the span reports {recorded[0].status.status_code.name} over a failed "
        "operation, so the trace says finalization succeeded"
    )


def test_a_voice_event_inside_its_stage_is_correlated() -> None:
    """The spans are most of the correlation gap, asserted rather than assumed.

    `emit_event()` stamps `trace_id`/`span_id` from the active span and always
    could — 97 % of records lacked them because there was no active span here,
    not because the plumbing was missing. If this fails after the spans land, the
    spans are in the wrong place.
    """
    from tests.utils.broad_log import capture_broad_log

    with tracing_enabled(), capture_broad_log() as stream:
        with telemetry.broad_span(
            "voice.stt_decode", component="voice", operation="stt"
        ):
            emit_event(
                "test.f12_correlated",
                severity=logging.INFO,
                component="voice",
                operation="stt",
                outcome="success",
            )

    import json

    records = [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if "test.f12_correlated" in line
    ]
    assert records, "the event was not emitted at all"
    assert records[0].get("trace_id"), (
        "an owned event emitted inside a voice span carries no trace_id, so its "
        f"logs and its trace cannot be read together: {records[0]}"
    )
