"""Interaction capture service, and the failure policy it enforces.

One `CaptureService` instance is installed at bootstrap. Every LLM boundary
opens an attempt BEFORE dispatching to the provider:

- the pre-dispatch canonical/native request is durably journaled first;
- stream/native events append in order; terminals commit immediately;
- if the pre-dispatch append fails, `runtime` mode raises
  `CaptureUnavailable` (a distinct result the boundary surfaces), and
  `evaluation` mode always stops; `disabled` skips capture entirely but is
  forbidden for acceptance routes (enforced at those routes).

The service also emits the content-free broad twin for each attempt
(provider, operation, sizes, tokens, finish class, duration, outcome) —
never prompts, bodies, or exception messages.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import sqlite3
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from therapy.observability import clock
from therapy.observability.capture_policy import (
    MetadataCapture,
    active_metadata_capture,
)
from therapy.observability.config import ObservabilityConfig
from therapy.observability.context import (
    TraceContext,
    current_trace_context,
    new_interaction_id,
)
from therapy.observability.interactions import (
    InteractionError,
    InteractionRecord,
    InteractionRequest,
    InteractionResponse,
    JsonValue,
    ProviderNative,
    StreamEvent,
)
from therapy.observability.journal import (
    AsyncJournalWriter,
    JournalError,
    JournalHealth,
    JournalStore,
)
from therapy.observability.logging import emit_event
from therapy.observability.loop_heartbeat import SERVER_LOOP, LoopRole
from therapy.observability.model import (
    CaptureMode,
    InteractionEventKind,
    InteractionOperation,
    InteractionStatus,
    Outcome,
    Provider,
)
from therapy.observability.stall_dump import (
    TRACER_EVENT,
    SupervisorChannel,
    TracerDeclaration,
)
from therapy.server.data_marker import DataVolumeRefused, confined_sqlite_path


class CaptureUnavailable(RuntimeError):
    """Pre-dispatch capture failed; the boundary decides how to surface it."""


class _ClosableWorker(Protocol):
    """Lifecycle contract for the optional selected-backend worker."""

    async def close(self, timeout: float = 5.0) -> None: ...


def _utcnow_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


@dataclass
class AttemptHandle:
    """Journal-backed handle for one provider attempt."""

    service: CaptureService
    record: InteractionRecord
    _sequence: int = 0
    _started_monotonic: float = 0.0
    _first_token_monotonic: float | None = None
    _closed: bool = False
    client_turn_id: str | None = None
    _metadata_capture: MetadataCapture | None = None

    def _finish_metadata(self, outcome: str) -> bool:
        if self._metadata_capture is None:
            return False
        if not self._closed:
            self._closed = True
            self._metadata_capture.record(outcome, self._started_monotonic)
        return True

    @property
    def interaction_id(self) -> str:
        return self.record.interaction_id

    async def record_event(
        self, kind: InteractionEventKind, payload: dict[str, JsonValue]
    ) -> None:
        if self._metadata_capture is not None or self.service.writer is None or self._closed:
            return
        if (
            kind in (InteractionEventKind.STREAM_DELTA, InteractionEventKind.TOOL_DELTA)
            and self._first_token_monotonic is None
        ):
            self._first_token_monotonic = clock.now()
        sequence = self._sequence
        self._sequence += 1
        try:
            await self.service.writer.append_stream_event(
                self.record.interaction_id, sequence, kind, _utcnow_iso(), payload
            )
        except JournalError:
            raise
        except Exception as exc:
            raise JournalError(f"stream append failed: {type(exc).__name__}") from exc

    async def succeed(
        self,
        response: InteractionResponse,
        native_terminal: dict[str, JsonValue],
        *,
        finish_class: str = "stop",
    ) -> None:
        if self._finish_metadata("completed"):
            return
        await self._finish(
            InteractionStatus.SUCCEEDED,
            {
                "response": _response_json(response),
                "provider_terminal": native_terminal,
            },
            outcome=Outcome.SUCCESS,
            finish_class=finish_class,
            response=response,
        )

    async def fail(
        self,
        error: InteractionError,
        native_terminal: dict[str, JsonValue] | None = None,
        *,
        finish_class: str = "provider_error",
        outcome: Outcome = Outcome.ERROR,
    ) -> None:
        if self._finish_metadata("error"):
            return
        payload: dict[str, JsonValue] = {
            "error": {
                "http_status": error.http_status,
                "provider_type": error.provider_type,
                "provider_code": error.provider_code,
                "provider_error_body": error.provider_error_body,
                "retry_attempt": error.retry_attempt,
                "provider_request_id": error.provider_request_id,
            }
        }
        if native_terminal is not None:
            payload["provider_terminal"] = native_terminal
        await self._finish(
            InteractionStatus.FAILED,
            payload,
            outcome=outcome,
            finish_class=finish_class,
            error=error,
        )

    async def incomplete(self, reason: str) -> None:
        if self._finish_metadata("cancelled"):
            return
        if self.service.writer is None or self._closed:
            return
        self._closed = True
        try:
            await self.service.writer.mark_incomplete(
                self.record.interaction_id, reason
            )
        finally:
            self.service.emit_twin(
                self.record,
                outcome=Outcome.INCOMPLETE,
                finish_class="incomplete",
                duration_ms=self._duration_ms(),
                ttft_ms=self._ttft_ms(),
                client_turn_id=self.client_turn_id,
            )

    async def abandon(self, reason: str) -> None:
        """Close as `incomplete` on behalf of a caller that is being cancelled.

        The caller re-raises its cancellation right after, so the close must
        neither be cut short by a second cancel nor raise in the cancellation's
        place: it runs shielded, and a journal failure is reported as
        `capture_degraded` instead of propagated.
        """
        closing = asyncio.ensure_future(self.incomplete(reason))
        closing.add_done_callback(_report_abandon_failure)
        with contextlib.suppress(Exception):  # reported by the callback
            await asyncio.shield(closing)

    async def _finish(
        self,
        status: InteractionStatus,
        terminal: dict[str, JsonValue],
        *,
        outcome: Outcome,
        finish_class: str,
        response: InteractionResponse | None = None,
        error: InteractionError | None = None,
    ) -> None:
        if self.service.writer is None or self._closed:
            return
        self._closed = True
        try:
            if status is InteractionStatus.SUCCEEDED:
                await self.service.writer.finish_success(
                    self.record.interaction_id, terminal
                )
            else:
                await self.service.writer.finish_error(
                    self.record.interaction_id, terminal
                )
        finally:
            usage = (response.usage if response else None) or {}
            self.service.emit_twin(
                self.record,
                outcome=outcome,
                finish_class=finish_class,
                duration_ms=self._duration_ms(),
                ttft_ms=self._ttft_ms(),
                output_chars=len(response.completion or "") if response else 0,
                usage=usage,
                retry_count=error.retry_attempt if error else 0,
                status_class=_status_class(error.http_status if error else 200),
                client_turn_id=self.client_turn_id,
                error_type=error.provider_type if error else None,
            )

    def _duration_ms(self) -> float | None:
        """How long this attempt ran, or None when the clock cannot say.

        The twin is worth emitting either way -- outcome, finish class, usage
        and token counts are all still true -- so the attempt is published with
        this field absent rather than with a zero that would read as an instant
        request.
        """
        elapsed = clock.measure(self._started_monotonic)
        if elapsed is None:
            clock.record_clock_refusal()
            return None
        return elapsed * 1000

    def _ttft_ms(self) -> float | None:
        # Two stored readings rather than one and `now`, so this needs the
        # two-argument form: a first token stamped on one vCPU and a start
        # stamped on another can come back out of order, and a negative
        # time-to-first-token is exactly the shape this module exists to refuse.
        if self._first_token_monotonic is None:
            return None
        seconds = clock.measure_between(
            self._started_monotonic, self._first_token_monotonic
        )
        if seconds is None:
            clock.record_clock_refusal()
            return None
        return seconds * 1000


def _report_abandon_failure(closing: asyncio.Future[None]) -> None:
    """Surface a failed `abandon` close, which nobody awaits once re-cancelled."""
    if closing.cancelled():
        return
    error = closing.exception()
    if error is None:
        return
    emit_event(
        "capture_degraded",
        severity=logging.ERROR,
        component="journal",
        operation="mark_incomplete",
        outcome="error",
        error_type=type(error).__name__,
        rate_limited=True,
    )


def _response_json(response: InteractionResponse) -> dict[str, JsonValue]:
    from dataclasses import asdict

    return asdict(response)


def _status_class(status: int | None) -> str:
    if status is None:
        return "none"
    return f"{status // 100}xx"


class CaptureService:
    """Owns the journal writer and the capture-mode policy."""

    def __init__(
        self,
        writer: AsyncJournalWriter | None,
        *,
        mode: CaptureMode,
        build_version: str = "0.1.0",
        policy_version: str = "p1",
        config_version: str = "c1",
        journal: JournalStore | None = None,
    ) -> None:
        self.writer = writer
        self.journal = journal
        self.mode = mode
        self._versions = (build_version, policy_version, config_version)

    async def start_attempt(
        self,
        *,
        operation: InteractionOperation,
        provider: Provider,
        requested_model: str,
        request: InteractionRequest,
        provider_request: dict[str, JsonValue],
        prompt_template_version: str = "v1",
        language: str = "unknown",
        modality: str = "text",
        session_id: str | None = None,
        turn_id: int | None = None,
        client_turn_id: str | None = None,
        pc_id: str | None = None,
    ) -> AttemptHandle:
        """Durable pre-dispatch commit; must succeed before provider I/O.

        `pc_id` names the voice connection the attempt answers, on the broad
        `llm.attempt_started` line only; the journal record does not carry it.
        """
        # Cross-plane correlation (audit H-01): the journal row carries the
        # ACTIVE broad span's IDs so Tempo, journal, and Phoenix join on the
        # same trace. That preference used to live here and nowhere else, which
        # is precisely why the broad plane did not share it — `emit_event()`
        # read the contextvar and got a minted id for the same operation.
        # It now belongs to `current_trace_context()`, so both planes
        # resolve one trace the one way.
        metadata_capture = active_metadata_capture.get()
        context = current_trace_context()
        record = InteractionRecord(
            interaction_id=new_interaction_id(),
            trace_id=context.trace_id,
            span_id=context.span_id,
            operation=operation,
            provider=provider,
            requested_model=requested_model,
            actual_model="",
            prompt_template_version=prompt_template_version,
            request=InteractionRequest("", ()) if metadata_capture is not None else request,
            response=InteractionResponse(),
            stream=(),
            error=None,
            provider_native=ProviderNative(request={} if metadata_capture is not None else provider_request),
            language=language,
            modality=modality,
            build_version=self._versions[0],
            policy_version=self._versions[1],
            config_version=self._versions[2],
            started_at=_utcnow_iso(),
            completed_at=None,
            status=InteractionStatus.STARTED,
            session_id=session_id,
            turn_id=turn_id,
        )
        handle = AttemptHandle(
            service=self,
            record=record,
            _started_monotonic=clock.now(),
            client_turn_id=client_turn_id,
            _metadata_capture=metadata_capture,
        )
        if metadata_capture is not None:
            return handle
        if self.mode is CaptureMode.EVALUATION and self.writer is None:
            raise CaptureUnavailable("evaluation capture requires a journal")
        if self.mode is CaptureMode.DISABLED:
            return handle
        if self.writer is None:
            # Documented availability exception: the journal failed at
            # startup; product stays available but every attempt leaves a
            # visible, rate-limited gap instead of a silent hole.
            emit_event(
                "capture_degraded",
                severity=logging.ERROR,
                component="journal",
                operation="start_attempt",
                outcome="error",
                error_type="JournalUnavailable",
                rate_limited=True,
            )
            return handle
        write_started = clock.now()
        try:
            account = _journal_account()
            if account is None:
                await self.writer.start_attempt(record)
            else:
                await self.writer.start_attempt(record, account_id=account)
        except Exception as exc:
            emit_event(
                "capture_degraded",
                severity=logging.ERROR,
                component="journal",
                operation="start_attempt",
                outcome="error",
                error_type=type(exc).__name__,
                rate_limited=True,
            )
            from therapy.observability.telemetry import record_metric

            record_metric(
                "therapy_llm_capture_records_total",
                1,
                {"operation": operation.value, "status": "failed"},
            )
            # Evaluation stops immediately; runtime returns a distinct
            # capture-unavailable result — continuing is the boundary's
            # explicitly documented safety/availability exception.
            raise CaptureUnavailable(
                f"pre-dispatch journal append failed: {type(exc).__name__}"
            ) from exc
        write_s = clock.measure(write_started)
        if write_s is None:
            clock.record_clock_refusal()
        # The twin of `llm.attempt`, which reports only how a model call ended.
        # When it began was recorded in the journal and nowhere else, so the one
        # question "is a model call in flight right now" could be asked only by
        # opening that database — and the journal is SQLite in WAL mode, whose
        # shared-memory index is mapped by every connection. An observer that
        # opened it from outside the container, across the shared mount, killed
        # the server with SIGBUS while it wrote. Emitted after the durable
        # pre-dispatch commit, so it says the call is committed rather than
        # merely intended, and the pair now brackets the call in the log alone.
        # `duration_ms` is that durable write's alone: the journal has one writer
        # every attempt contends for, and this is where the contention shows.
        emit_event(
            "llm.attempt_started",
            severity=logging.INFO,
            component="llm",
            operation=operation.value,
            outcome="started",
            duration_ms=None if write_s is None else round(write_s * 1000, 3),
            turn_id=handle.client_turn_id,
            pc_id=pc_id,
            trace_context=TraceContext(record.trace_id, record.span_id),
        )
        return handle

    def emit_twin(
        self,
        record: InteractionRecord,
        *,
        outcome: Outcome,
        finish_class: str,
        duration_ms: float | None,
        ttft_ms: float | None = None,
        output_chars: int = 0,
        usage: dict[str, JsonValue] | None = None,
        retry_count: int = 0,
        status_class: str = "2xx",
        client_turn_id: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """Content-free broad twin + O2 instruments."""
        emit_event(
            "llm.attempt",
            severity=logging.INFO,
            component="llm",
            operation=record.operation.value,
            outcome=outcome.value,
            duration_ms=duration_ms,
            error_type=error_type,
            retry_count=retry_count,
            turn_id=client_turn_id,
            trace_context=TraceContext(record.trace_id, record.span_id),
        )
        from therapy.observability.telemetry import record_metric

        dims = {
            "provider": record.provider.value,
            "operation": record.operation.value,
            "outcome": outcome.value,
        }
        record_metric("therapy_llm_requests_total", 1, dims)
        record_metric(
            "therapy_llm_capture_records_total",
            1,
            {
                "operation": record.operation.value,
                "status": "journaled" if self.writer is not None else "failed",
            },
        )
        if ttft_ms is not None:
            record_metric(
                "therapy_llm_time_to_first_token_seconds", ttft_ms / 1000, dims
            )
        for key, instrument in (
            ("input_tokens", "therapy_llm_input_tokens_total"),
            ("prompt_tokens", "therapy_llm_input_tokens_total"),
            ("output_tokens", "therapy_llm_output_tokens_total"),
            ("completion_tokens", "therapy_llm_output_tokens_total"),
        ):
            value = (usage or {}).get(key)
            if isinstance(value, int | float) and value > 0:
                record_metric(
                    instrument,
                    value,
                    {"provider": dims["provider"], "operation": dims["operation"]},
                )
        if status_class == "4xx" and finish_class == "rate_limit":
            record_metric(
                "therapy_llm_rate_limits_total",
                1,
                {"provider": dims["provider"], "operation": dims["operation"]},
            )
        if retry_count:
            retry_reason = (
                "rate_limit"
                if status_class == "4xx" and finish_class == "rate_limit"
                else "transient"
            )
            record_metric(
                "therapy_llm_retries_total",
                retry_count,
                {
                    "provider": dims["provider"],
                    "operation": dims["operation"],
                    "reason": retry_reason,
                },
            )
        result = "ok" if output_chars else "empty"
        if outcome is Outcome.SUCCESS:
            record_metric(
                "therapy_llm_output_total",
                1,
                {
                    "provider": dims["provider"],
                    "operation": dims["operation"],
                    "result": result,
                },
            )


_service: CaptureService | None = None


def set_capture_service(service: CaptureService | None) -> None:
    global _service
    _service = service


def _journal_account() -> str | None:
    """The invited account a model call speaks for; ``None`` is the owner's."""
    from therapy.accounts.scope import current_account

    account = current_account.get()
    return None if account is None or account.is_owner else account.account_id


def capture_service() -> CaptureService | None:
    return _service


def capture_store() -> JournalStore | None:
    """This process's journal, for a close that is not any one attempt's (T14)."""
    return _service.journal if _service is not None else None


_MAX_STORAGE_WALK_ENTRIES = 10_000


def _bounded_directory_size(path: Path) -> tuple[int, bool]:
    """Return a symlink-free directory size and whether the bounded walk completed."""
    import os
    import stat

    try:
        details = os.lstat(path)
    except FileNotFoundError:
        return 0, True
    except OSError:
        return 0, False
    if not stat.S_ISDIR(details.st_mode):
        return 0, False

    total = 0
    visited = 0
    pending = [path]
    complete = True
    while pending:
        current = pending.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    visited += 1
                    if visited > _MAX_STORAGE_WALK_ENTRIES:
                        return total, False
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(current / entry.name)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        complete = False
        except OSError:
            complete = False
    return total, complete


def _bounded_file_size(path: Path) -> tuple[int, bool]:
    """Return a regular-file size without following symlinks."""
    import os
    import stat

    try:
        details = os.lstat(path)
    except FileNotFoundError:
        return 0, True
    except OSError:
        return 0, False
    if not stat.S_ISREG(details.st_mode):
        return 0, False
    return details.st_size, True


def _bounded_backup_size(data_dir: Path) -> tuple[int, bool]:
    """Aggregate only migration backup files from the product-data root."""
    import os

    total = 0
    try:
        with os.scandir(data_dir) as entries:
            for index, entry in enumerate(entries, start=1):
                if index > _MAX_STORAGE_WALK_ENTRIES:
                    return total, False
                if not (
                    entry.name.startswith(("therapy.db", "therapy-v2.db")) and entry.name.endswith(".bak")
                ):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                except OSError:
                    return total, False
    except OSError:
        return total, False
    return total, True


def inspect_product_storage() -> None:
    """Collect bounded product-storage gauges without escaping maintenance."""
    import os
    import shutil

    from therapy.observability.telemetry import record_metric

    data_dir = Path(os.environ.get("THERAPY_DATA_DIR", "data"))
    from therapy.database import database_path

    db_path = database_path(data_dir)
    outcome = "success"
    try:
        collectors = (
            ("db", lambda: _bounded_file_size(db_path)),
            ("wal", lambda: _bounded_file_size(db_path.with_name(db_path.name + "-wal"))),
            ("audio", lambda: _bounded_directory_size(data_dir / "audio")),
            ("research", lambda: _bounded_directory_size(data_dir / "research")),
            ("model_cache", lambda: _bounded_directory_size(data_dir / "models")),
            ("backups", lambda: _bounded_backup_size(data_dir)),
        )
        for kind, collect in collectors:
            size, complete = collect()
            if complete:
                record_metric("therapy_data_bytes", size, {"kind": kind})
            else:
                outcome = "error"
        try:
            free = shutil.disk_usage(data_dir).free
        except OSError:
            outcome = "error"
        else:
            record_metric("therapy_disk_free_bytes", free)
        try:
            filesystem = os.statvfs(data_dir)
        except OSError:
            outcome = "error"
        else:
            record_metric("therapy_disk_free_inodes", filesystem.f_favail)
        if not _inspect_product_backlogs(db_path):
            outcome = "error"
        record_metric("therapy_storage_inspections_total", 1, {"outcome": outcome})
    except Exception:
        try:
            record_metric("therapy_storage_inspections_total", 1, {"outcome": "error"})
        except Exception:
            pass


def _inspect_product_backlogs(db_path: Path) -> bool:
    """Publish content-free pending-work gauges from the product database."""
    db_path = confined_sqlite_path(db_path)
    if not db_path.is_file():
        return False
    from datetime import UTC, datetime

    from therapy.observability.telemetry import record_metric

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(
            f"{db_path.absolute().as_uri()}?mode=ro", uri=True, timeout=1.0
        )
        connection.row_factory = sqlite3.Row
        tables = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "observation_inbox" in tables:
            row = connection.execute(
                """
                SELECT COUNT(*) AS count, MIN(created_at) AS oldest
                FROM observation_inbox WHERE processed_at IS NULL
                """
            ).fetchone()
            record_metric("therapy_observation_backlog", int(row["count"]))
            if row["oldest"] is not None:
                oldest = datetime.fromisoformat(str(row["oldest"]))
                record_metric(
                    "therapy_observation_oldest_pending_unixtime",
                    oldest.replace(tzinfo=oldest.tzinfo or UTC).timestamp(),
                )
        if "pending_insights" in tables:
            rows = connection.execute(
                """
                SELECT state, COUNT(*) AS count, MIN(proposed_at) AS oldest
                FROM pending_insights
                WHERE state IN ('queued','delivered','shown','snoozed')
                GROUP BY state
                """
            ).fetchall()
            by_state = {str(row["state"]): row for row in rows}
            for state in ("queued", "delivered", "shown", "snoozed"):
                row = by_state.get(state)
                record_metric(
                    "therapy_insight_backlog",
                    int(row["count"]) if row is not None else 0,
                    {"state": state},
                )
                if row is not None and row["oldest"] is not None:
                    oldest = datetime.fromisoformat(str(row["oldest"]))
                    record_metric(
                        "therapy_insight_oldest_pending_unixtime",
                        oldest.replace(tzinfo=oldest.tzinfo or UTC).timestamp(),
                        {"state": state},
                    )
        for table, kind in (("nodes", "node"), ("edges", "edge")):
            if table not in tables:
                continue
            row = connection.execute(
                f"SELECT COUNT(*) AS count FROM {table} "
                "WHERE status = 'needs_revalidation'"
            ).fetchone()
            record_metric(
                "therapy_graph_revalidation_backlog",
                int(row["count"]),
                {"kind": kind},
            )
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return False
    finally:
        if connection is not None:
            connection.close()
    return True


async def _stall_watch(
    threshold_s: float, poll_s: float, beacon: SupervisorChannel | None
) -> None:
    """Hold the stall watch open for the life of the process.

    A task rather than a wrapper around `_health_monitor`, because the two
    answer different questions on different clocks: the health monitor samples
    every 15 s, and a 4 s stall that starts and ends between two of its ticks
    is exactly the one that dropped a call.

    The floor is passed in rather than defaulted here. It used to be neither —
    the watcher's own defaults applied, so the deployment had no say, and the
    one floor everybody got was above several of the budgets a stall would have
    to explain.
    """
    import asyncio as _asyncio

    from therapy.observability.stalls import watch_event_loop_stalls

    async with watch_event_loop_stalls(
        threshold_s=threshold_s, poll_s=poll_s, beacon=beacon
    ):
        await _asyncio.Event().wait()


def _open_supervisor_channel() -> SupervisorChannel | None:
    """The supervisor's heartbeat channel, when this server is supervised."""
    return open_supervisor_channel(SERVER_LOOP, component="runtime")


def open_supervisor_channel(
    role: LoopRole, *, component: str
) -> SupervisorChannel | None:
    """`role`'s heartbeat channel to the supervisor, when this process is supervised.

    A channel that was named and cannot be opened is reported, not swallowed:
    the supervisor then waits on a heartbeat that never comes, and its own
    missing-beat error is only half the story without the reason here.
    """
    try:
        return SupervisorChannel.from_env(
            functools.partial(_report_tracer_declaration, component=component), role
        )
    except (OSError, ValueError) as exc:
        emit_event(
            "event_loop.heartbeat.channel",
            severity=logging.ERROR,
            component=component,
            operation="event_loop",
            outcome="error",
            error_type=type(exc).__name__,
        )
        return None


def _report_tracer_declaration(
    _pid: int, declaration: TracerDeclaration, *, component: str = "runtime"
) -> None:
    """Log what came of letting the supervisor's dumper, and only it, trace us."""
    emit_event(
        TRACER_EVENT,
        severity=(
            logging.INFO
            if declaration.outcome in ("declared", "unsupported")
            else logging.ERROR
        ),
        component=component,
        operation="event_loop",
        outcome=declaration.outcome,
        error_type=declaration.error_type,
    )


_EARLY_WAKE_TOLERANCE_S = (
    clock.INCOHERENCE_BOUND_S + time.get_clock_info("monotonic").resolution
)
"""How far short of its own interval a healthy sleep is allowed to come back.

Two independent reasons, added because both apply at once. asyncio fires a timer
up to one clock resolution BEFORE its deadline on purpose -- `BaseEventLoop`
adds `self._clock_resolution` when deciding which timers are ready -- so a sleep
returning marginally early is correct behaviour, not lateness. And this
container's monotonic clock disagrees with itself across vCPUs (see
`therapy.observability.clock`), which can shorten any measured interval again.
"""


def _loop_lag_seconds(slept: float, interval_s: float) -> float | None:
    """How late the loop woke, or `None` if these two numbers cannot say.

    Lag is LATENESS, so zero is its floor: a loop that woke on time is not
    negatively late, and `therapy_event_loop_lag_seconds` is a histogram whose
    buckets start at zero -- a negative value falls below the first boundary,
    where it is invisible as an observation and still subtracted from the sum.

    A shortfall inside the tolerance is reported as no lag at all. That is a
    real measurement, not an unknown dressed as zero: what it costs is the
    ability to resolve lateness below ~3 ms, and this instrument exists to catch
    the stalls that drop calls, which are two orders of magnitude bigger.

    A shortfall BEYOND the tolerance is a different animal. Nothing wakes that
    far ahead of a deadline it set on the same clock, so the premise has failed
    -- the readings are not comparable -- and the honest answer is that the
    interval is unknown. `None`, and the caller counts it.
    """
    lateness = slept - interval_s
    if lateness >= 0.0:
        return lateness
    if -lateness <= _EARLY_WAKE_TOLERANCE_S:
        return 0.0
    return None


async def _health_monitor(
    store: JournalStore | None,
    interval_s: float = 15.0,
    *,
    retention_days: int = 30,
    ack_backend: str | None = None,
) -> None:
    """Owned event-loop lag + capture-health gauges.

    Loop lag is measured as sleep drift — the authoritative signal (plan
    journal gauges publish last-success timestamps, never
    precomputed ages."""
    import asyncio as _asyncio
    from datetime import datetime

    from therapy.observability.model import WorkloadClass
    from therapy.observability.telemetry import record_metric, run_in_thread

    tick = 0
    storage_interval_ticks = max(1, int(600 / max(interval_s, 0.001)))
    while True:
        started = clock.now()
        try:
            await _asyncio.sleep(interval_s)
        except _asyncio.CancelledError:
            return
        tick += 1
        slept = clock.measure(started)
        lag = None if slept is None else _loop_lag_seconds(slept, interval_s)
        if lag is None:
            clock.record_clock_refusal()
        else:
            record_metric("therapy_event_loop_lag_seconds", lag)
        record_metric("therapy_event_loop_tasks", len(_asyncio.all_tasks()))
        if tick == 1 or tick % storage_interval_ticks == 0:
            await run_in_thread(WorkloadClass.MAINTENANCE, inspect_product_storage)
        checkpoint_tick = tick % max(1, int(600 / interval_s)) == 0
        if checkpoint_tick:
            # AC-1 P1-a: therapy-v2.db runs with `wal_autocheckpoint=0`, so
            # checkpoint owner + member product stores independently of journal health.
            try:
                await run_in_thread(
                    WorkloadClass.MAINTENANCE, _checkpoint_account_stores
                )
            except Exception as exc:
                emit_event(
                    "journal.product_checkpoint_failed",
                    severity=logging.ERROR,
                    component="journal",
                    operation="maintenance",
                    outcome="error",
                    error_type=type(exc).__name__,
                    rate_limited=True,
                )
        if store is None:
            continue
        try:
            health = await run_in_thread(WorkloadClass.MAINTENANCE, store.health)
        except Exception as exc:
            emit_event(
                "journal.health_failed",
                severity=logging.ERROR,
                component="journal",
                operation="health",
                outcome="error",
                error_type=type(exc).__name__,
                rate_limited=True,
            )
            continue
        record_metric(
            "therapy_sqlite_wal_bytes", health.wal_bytes, {"component": "journal"}
        )
        try:
            journal_bytes = store.path.stat().st_size
        except OSError as exc:
            emit_event(
                "journal.size_inspection_failed",
                severity=logging.WARNING,
                component="journal",
                operation="inspect_size",
                outcome="error",
                error_type=type(exc).__name__,
                rate_limited=True,
            )
        else:
            record_metric("therapy_llm_capture_journal_bytes", journal_bytes)
        from therapy.observability.journal import JOURNAL_SCHEMA_VERSION

        record_metric(
            "therapy_schema_version",
            JOURNAL_SCHEMA_VERSION,
            {"component": "journal"},
        )
        if health.oldest_unexported_at:
            try:
                oldest = datetime.fromisoformat(health.oldest_unexported_at)
                record_metric(
                    "therapy_llm_capture_oldest_unexported_unixtime",
                    oldest.timestamp(),
                )
            except ValueError:
                emit_event(
                    "journal.health_invalid_timestamp",
                    severity=logging.WARNING,
                    component="journal",
                    operation="health",
                    outcome="error",
                    error_type="ValueError",
                    rate_limited=True,
                )
        # periodic maintenance off the hot path: passive checkpoint
        # roughly every 10 minutes, retention + integrity check hourly.
        try:
            if checkpoint_tick:
                await run_in_thread(WorkloadClass.MAINTENANCE, store.checkpoint)
                record_metric(
                    "therapy_sqlite_checkpoint_last_success_unixtime",
                    time.time(),
                    {"component": "journal"},
                )
            if tick % max(1, int(3600 / interval_s)) == 0:
                await run_in_thread(
                    WorkloadClass.MAINTENANCE,
                    store.apply_retention,
                    retention_days,
                    require_ack_backend=ack_backend,
                )
                if await run_in_thread(
                    WorkloadClass.MAINTENANCE, store.integrity_check
                ):
                    record_metric(
                        "therapy_sqlite_integrity_last_success_unixtime",
                        time.time(),
                        {"component": "journal"},
                    )
        except Exception as exc:
            emit_event(
                "journal.maintenance_failed",
                severity=logging.ERROR,
                component="journal",
                operation="maintenance",
                outcome="error",
                error_type=type(exc).__name__,
                rate_limited=True,
            )


async def _product_wal_maintenance(*, interval_s: float = 600.0) -> None:
    """Checkpoint owner and member product WALs even when telemetry is disabled."""
    import asyncio as _asyncio

    from therapy.observability.model import WorkloadClass
    from therapy.observability.telemetry import run_in_thread

    while True:
        try:
            await _asyncio.sleep(interval_s)
        except _asyncio.CancelledError:
            return
        try:
            await run_in_thread(WorkloadClass.MAINTENANCE, _checkpoint_account_stores)
        except Exception as exc:
            emit_event(
                "journal.product_checkpoint_failed",
                severity=logging.ERROR,
                component="journal",
                operation="maintenance",
                outcome="error",
                error_type=type(exc).__name__,
                rate_limited=True,
            )


def _checkpoint_account_stores() -> None:
    """Checkpoint owner and every active member account's therapy-v2.db WAL."""
    from therapy.accounts.catalog import member_accounts
    from therapy.memory.store import MemoryStore

    try:
        MemoryStore().checkpoint()
    except Exception as exc:
        emit_event(
            "journal.owner_checkpoint_failed",
            severity=logging.WARNING,
            component="journal",
            operation="checkpoint",
            outcome="error",
            error_type=type(exc).__name__,
            rate_limited=True,
        )
    try:
        members = member_accounts()
    except Exception as exc:
        emit_event(
            "journal.member_enumeration_failed",
            severity=logging.WARNING,
            component="journal",
            operation="checkpoint",
            outcome="error",
            error_type=type(exc).__name__,
            rate_limited=True,
        )
        return
    for _account_id, root in members:
        try:
            MemoryStore(root).checkpoint()
        except Exception as exc:
            emit_event(
                "journal.member_checkpoint_failed",
                severity=logging.WARNING,
                component="journal",
                operation="checkpoint",
                outcome="error",
                error_type=type(exc).__name__,
                rate_limited=True,
            )


@dataclass
class CaptureRuntime:
    """Everything the app lifespan owns: journal, writer, service, worker."""

    store: JournalStore | None
    writer: AsyncJournalWriter | None
    service: CaptureService
    worker: _ClosableWorker | None = None
    monitor: asyncio.Task[None] | None = None
    stall_watch: asyncio.Task[None] | None = None
    beacon: SupervisorChannel | None = None

    async def stop_maintenance(self, timeout: float = 5.0) -> None:
        """Stop background exporter and health monitor while keeping the writer open."""
        import contextlib

        if self.monitor is not None:
            task, self.monitor = self.monitor, None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, min(2.0, timeout))
        if self.worker is not None:
            worker, self.worker = self.worker, None
            await worker.close(timeout)

    async def flush(self) -> None:
        """Flush any queued journal writes without closing the writer."""
        if self.writer is not None:
            await self.writer.flush()

    async def close(self, timeout: float = 5.0) -> None:
        """Bounded flush + close; never blocks product shutdown."""
        import contextlib

        set_capture_service(None)
        for task in (self.monitor, self.stall_watch):
            if task is None:
                continue
            task.cancel()
            # CancelledError is a BaseException, so suppressing Exception lets
            # the cancellation we just asked for escape into our own caller —
            # which is the app's shutdown, taking the rest of it with it.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, 2.0)
        self.monitor = None
        self.stall_watch = None
        if self.beacon is not None:
            self.beacon.close()
        if self.worker is not None:
            await self.worker.close(timeout)
            self.worker = None
        if self.writer is not None:
            try:
                await self.writer.flush()
            except Exception:
                pass
            await self.writer.close(timeout)

    def health(self) -> JournalHealth | None:
        """Return a content-free journal snapshot when capture is available."""
        return self.store.health() if self.store is not None else None


async def start_capture(
    config: ObservabilityConfig,
    *,
    build_version: str = "0.1.0",
    recover: bool = True,
    incarnation: str | None = None,
    writer_boot_id: str | None = None,
    live_boot_ids: Collection[str] | None = None,
    include_legacy_null: bool = True,
    start_maintenance: bool = True,
) -> CaptureRuntime:
    """Open the journal, recover stale attempts, install the service.

    Journal failure degrades capture visibly (rate-limited `capture_degraded`
    per attempt) but never blocks product startup in runtime mode.

    `recover=False` is a conversation worker's writer on the shared journal (C2
    §6.7): the attempts open in there may be another process's, and the export,
    the server's supervisor beacon and the health monitor, which checkpoints and
    applies retention, are main's alone. Its rows carry its `incarnation`, so main
    can close the ones it leaves open if it dies (T14).
    """
    from therapy.observability.journal import JournalStore

    store: JournalStore | None = None
    writer: AsyncJournalWriter | None = None
    try:
        store = JournalStore(
            config.journal_path,
            incarnation=incarnation,
            writer_boot_id=writer_boot_id,
        )
        recovered = (
            store.recover(
                live_boot_ids=live_boot_ids,
                include_legacy_null=include_legacy_null,
            )
            if recover
            else 0
        )
        if recovered:
            emit_event(
                "capture_recovered_incomplete",
                severity=logging.WARNING,
                component="journal",
                operation="recover",
                outcome="success",
                count=recovered,
            )
        writer = AsyncJournalWriter(
            store,
            queue_size=config.queue_size,
            group_commit_ms=config.group_commit_ms,
        )
        await writer.start()
    except DataVolumeRefused:
        raise
    except Exception as exc:
        emit_event(
            "capture_degraded",
            severity=logging.CRITICAL,
            component="journal",
            operation="open",
            outcome="error",
            error_type=type(exc).__name__,
        )
        store, writer = None, None
        if config.capture_mode is CaptureMode.EVALUATION:
            raise CaptureUnavailable("evaluation mode requires the journal") from exc

    service = CaptureService(
        writer,
        mode=config.capture_mode,
        build_version=build_version,
        journal=store,
    )
    set_capture_service(service)
    if not recover or not start_maintenance:
        return CaptureRuntime(store=store, writer=writer, service=service)

    # Selected-backend export: asynchronous, ACK-gated, retryable.
    # A backend outage rolls back to journal-only, never capture-off.
    worker = None
    if store is not None and config.interaction_backend != "journal":
        from therapy.observability.exporters import ExportWorker
        from therapy.observability.telemetry import make_interaction_exporter

        exporter = make_interaction_exporter(config)
        if exporter is not None:
            worker = ExportWorker(store, exporter)
            await worker.start()

    monitor = stall_watch = None
    import asyncio as _asyncio

    from therapy.observability.telemetry import state as telemetry_state

    # The supervisor dumps a stalled loop whatever the telemetry state, so its
    # heartbeat cannot wait on telemetry being exported.
    beacon = _open_supervisor_channel()
    poll_s = config.stall_poll_ms / 1000
    if telemetry_state().enabled:
        # `_health_monitor` records that the loop was late; this
        # records what made it late. It runs for the life of the process rather
        # than being started on suspicion, because a stall is only attributable
        # while it is happening — anything on the loop learns of one strictly
        # after the frame responsible has returned.
        stall_watch = _asyncio.create_task(
            _stall_watch(
                threshold_s=config.stall_threshold_ms / 1000,
                poll_s=poll_s,
                beacon=beacon,
            ),
            name="observability-stall-watch",
        )
        monitor = _asyncio.create_task(
            _health_monitor(
                store,
                retention_days=config.retention_days,
                ack_backend=(
                    config.interaction_backend
                    if config.interaction_backend != "journal"
                    else None
                ),
            ),
            name="observability-health",
        )
    else:
        monitor = _asyncio.create_task(
            _product_wal_maintenance(),
            name="observability-product-wal",
        )
        if beacon is not None:
            from therapy.observability.stalls import publish_loop_heartbeat

            # The watch's own cadence, so a supervised server beats alike either way.
            stall_watch = _asyncio.create_task(
                publish_loop_heartbeat(beacon, poll_s / 2),
                name="observability-loop-heartbeat",
            )

    return CaptureRuntime(
        store=store,
        writer=writer,
        service=service,
        worker=worker,
        monitor=monitor,
        stall_watch=stall_watch,
        beacon=beacon,
    )


def stream_event_from_delta(
    delta: str,
) -> tuple[InteractionEventKind, dict[str, JsonValue]]:
    return InteractionEventKind.STREAM_DELTA, {"delta": delta}


def build_stream_tuple(events: list[dict[str, JsonValue]]) -> tuple[StreamEvent, ...]:
    stream: list[StreamEvent] = []
    for index, event in enumerate(events):
        delta = event.get("delta")
        tool_delta = event.get("tool_delta")
        if delta is not None and not isinstance(delta, str):
            raise TypeError("stream delta must be text or null")
        if tool_delta is not None and not isinstance(tool_delta, str):
            raise TypeError("stream tool delta must be text or null")
        stream.append(
            StreamEvent(
                sequence=index,
                observed_at=str(event.get("observed_at", "")),
                delta=delta,
                tool_delta=tool_delta,
            )
        )
    return tuple(stream)
