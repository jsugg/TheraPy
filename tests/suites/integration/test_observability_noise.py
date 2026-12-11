"""The log stream is loud and says nothing.

Reproduction gate: these fail against the commit that introduces them, and name the
defect rather than the fix.

The field report counted 5 937 of 7 829 records as `third_party.opentelemetry`
at WARNING, each carrying no message, pushing the stream to 79 % WARNING and
burying 86 real errors. Re-measured on 2026-07-19 against an **idle** container:
5.2 such records per minute, 96.7 % of everything written. Extrapolated over the
field session that is ~5 900 — the same number, which says this is a steady
background loop, not something the owner's usage provokes.

The cause that time was an OTLP exporter retrying against a collector that had
no matching pipeline. Finding that took an hour of probing live containers,
because **the record cannot say it**: `RootPolicyFilter` replaces the message
with `third_party.<top-level package>`, so every OpenTelemetry logger — SDK,
exporter, instrumentation — collapses into one indistinguishable name. That
filter is not a bug; discarding library text is its whole job (audit C-03) and
the privacy boundary depends on it. The defect is that it discards the one thing
that is both safe and diagnostic.

Two properties are missing, and each is tested against its own inverse so the
fix cannot over-correct:

1. **Attribution.** `THIRD_PARTY_LOGGER_POLICY` already distinguishes
   `opentelemetry`, `opentelemetry.sdk` and `opentelemetry.exporter`. Those keys
   are constants in this repo, never caller data, so naming the matched key
   leaks nothing a reader of `logging.py` cannot already see — and it turns the
   policy table into the knob that controls how precisely logs can be read.
   The inverse: an *unvetted* logger must still collapse to its top-level
   package, because its name is not ours and may not be a module path.
2. **Volume.** A repeated third-party record must be counted, not reprinted.
   The inverse: owned events must not be swept into that suppression, and two
   different sources must never be merged into one count.
"""

from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from therapy.observability.logging import (
    BroadJsonFormatter,
    RateLimitFilter,
    RootPolicyFilter,
    emit_event,
)


@contextmanager
def _root_capture(
    rate_limit: RateLimitFilter | None = None,
) -> Generator[io.StringIO]:
    """The production stdout handler, writing to memory.

    Third-party records reach the root handler and never touch `therapy.broad`,
    so `capture_broad_log` cannot see them — the filters under test only run
    here. Built in the same order as `configure_stdout_json_logging` because
    that order is load-bearing: `RootPolicyFilter` sets the event name that
    `RateLimitFilter` then keys on.
    """
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(BroadJsonFormatter(service_version="test", environment="test"))
    handler.addFilter(RootPolicyFilter())
    handler.addFilter(rate_limit or RateLimitFilter())

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    try:
        yield stream
    finally:
        root.handlers, root.level = handlers, level


def _lines(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_a_failing_exporter_is_named_by_its_policy_prefix() -> None:
    """Reproduction: every OpenTelemetry logger reports the same name.

    This is the record that appeared 5 937 times. The policy table already
    separates the SDK from the exporters, and the exporter is the one that
    matters — an export loop is a whole subsystem silently going nowhere, while
    an SDK warning usually is not. Today both read `third_party.opentelemetry`,
    so the log cannot distinguish "telemetry is broken" from "telemetry said
    something", and the owner's real errors are buried under whichever it was.
    """
    with _root_capture() as stream:
        logging.getLogger("opentelemetry.exporter.otlp.proto.http._log_exporter").error(
            "Failed to export logs batch code: 404, reason: Not Found"
        )

    names = [line["event.name"] for line in _lines(stream)]
    assert names == ["third_party.opentelemetry.exporter"], (
        "the record names only the top-level package, so a failing exporter is "
        "indistinguishable from any other OpenTelemetry message — which is why "
        f"5 937 identical records could not be diagnosed at all; got {names}"
    )


def test_an_unknown_logger_still_collapses_to_its_top_level_package() -> None:
    """The inverse of the fix: precision is granted, never assumed.

    A policy key is a constant in this repo and safe to name. An unvetted
    logger's name is chosen by the library and is not guaranteed to be a module
    path — it can carry an id, a tenant, a filename. Attribution must therefore
    stop at the top-level distribution name for anything the policy table has
    not vetted. This passes today and must keep passing.
    """
    with _root_capture() as stream:
        logging.getLogger("somevendor.internal.tenant_42.module").warning("chatty")

    names = [line["event.name"] for line in _lines(stream)]
    assert names == ["third_party.somevendor"], (
        f"an unvetted logger's own naming reached the broad plane: {names}"
    )


def test_a_steady_third_party_flood_collapses_into_counted_records() -> None:
    """The volume half: the same record, printed once per occurrence.

    At 20 MB x 5 of rotation, six thousand of these evict the errors the owner
    is looking for. Owned events already opt into rate limiting; the passthrough
    records — the ones that actually flood — do not, which is exactly backwards.
    """
    with _root_capture() as stream:
        for _ in range(50):
            logging.getLogger("opentelemetry.exporter.otlp").error("export failed")

    lines = _lines(stream)
    assert len(lines) <= 2, (
        "50 identical third-party records were written 50 times; a repeated "
        f"passthrough must be counted, not reprinted; got {len(lines)}"
    )


def test_suppressed_volume_is_still_reported_as_a_count() -> None:
    """Suppression that loses the number is just a quieter blindness.

    The finding is explicit that whatever is warning six thousand times may be a
    real problem shouting into a void, so the count has to survive. The interval
    is shortened here rather than waited out; `RateLimitFilter` already carries
    the repeat forward into `count` for owned events, and the passthrough must
    reach the same place.
    """
    limiter = RateLimitFilter(interval_seconds=0.05)
    with _root_capture(limiter) as stream:
        for _ in range(20):
            logging.getLogger("opentelemetry.exporter.otlp").error("export failed")
        time.sleep(0.08)
        logging.getLogger("opentelemetry.exporter.otlp").error("export failed")

    written = _lines(stream)
    counts = [int(count) for line in written if (count := line.get("count"))]
    assert counts, (
        "the flood was dropped without recording how much of it there was, so "
        f"the log understates a failing subsystem; wrote {written}"
    )
    assert sum(counts) >= 20


def test_distinct_third_party_sources_are_never_merged() -> None:
    """The inverse of the volume fix: quieting is per source, not global.

    One library flooding must not make another library's first warning
    invisible — that would trade noise for a strictly worse defect, since the
    silenced record is the one nobody knows to look for.
    """
    with _root_capture() as stream:
        for _ in range(30):
            logging.getLogger("opentelemetry.exporter.otlp").error("export failed")
        logging.getLogger("httpx._client").warning("something else entirely")
        logging.getLogger("aiortc.rtcpeerconnection").warning("and another")

    names = {line["event.name"] for line in _lines(stream)}
    assert {"third_party.httpx", "third_party.aiortc"} <= names, (
        f"a flood from one library suppressed another's only record: {names}"
    )


def test_owned_events_are_not_swept_into_third_party_rate_limiting() -> None:
    """The inverse that protects the signal the owner is missing.

    `emit_event()` decides per call whether a record is rate-limited, and most
    owned events are not: an error that happens twice is two facts. Widening
    suppression to everything would silence the 86 real errors this section
    exists to surface.
    """
    with _root_capture() as stream:
        for _ in range(5):
            emit_event(
                "test.f11_owned",
                severity=logging.ERROR,
                component="memory",
                operation="write",
                outcome="error",
                error_type="TimeoutError",
            )

    names = [line["event.name"] for line in _lines(stream)]
    assert names == ["test.f11_owned"] * 5, (
        f"owned events were rate-limited without asking to be: {names}"
    )
