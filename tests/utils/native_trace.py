"""Collect ephemeral raw JSON traces without launching or observing the SUT.

This utility does not launch the SUT, persist data, or interpret native events.
Raw bytes remain ephemeral until a separately reviewed privacy projector exists.
The 64 MiB default bounds the decoded payload, not total process memory. A stuck
public synchronous CDP send cannot be interrupted here; callers must enforce an
outer deadline around the complete operation.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import Final, Literal, Protocol, cast
from uuid import uuid4

type Primitive = str | int | float | bool | None
type CdpCallback = Callable[[dict[str, object]], None]

_CATEGORIES: Final = (
    "disabled-by-default-mediastream",
    "blink.user_timing",
)
_MAX_STREAM_HANDLE_LENGTH: Final = 512
_MAX_SAFE_INTEGER: Final = 2**53
_UNSUPPORTED_ENUM: Final = "<unsupported>"


def _positive_finite_number(value: object) -> bool:
    """Return whether an external numeric boundary is finite and positive."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


class _CdpSession(Protocol):
    """Public CDP operations used by the collector."""

    def on(self, event: str, callback: CdpCallback) -> None: ...

    def remove_listener(self, event: str, callback: CdpCallback) -> None: ...

    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]: ...

    def detach(self) -> None: ...


class _Page(Protocol):
    """Public synchronous page operations used by the completion bridge."""

    def expose_function(
        self, name: str, callback: Callable[[], dict[str, Primitive]]
    ) -> object: ...

    def evaluate(self, expression: str, arg: object | None = None) -> object: ...

    def wait_for_function(
        self,
        expression: str,
        *,
        arg: object | None = None,
        timeout: float | None = None,
        polling: float | str | None = None,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class NativeTraceConfig:
    """Finite memory, iteration, and time ceilings for one trace."""

    max_decoded_bytes: int = 64 * 1024 * 1024
    max_chunks: int = 2048
    deadline_seconds: float = 10.0
    read_chunk_size: int = 65_536
    native_buffer_size_kb: int = 32 * 1024

    def __post_init__(self) -> None:
        for name in (
            "max_decoded_bytes",
            "max_chunks",
            "read_chunk_size",
            "native_buffer_size_kb",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not _positive_finite_number(self.deadline_seconds):
            raise ValueError("deadline_seconds must be positive and finite")


@dataclass(frozen=True, slots=True)
class TraceStreamResult:
    """Bounded stream bytes and transport-only outcome metadata."""

    raw_bytes: bytes | None = field(repr=False)
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    sha256: str | None
    failure_category: str | None
    failure_message: str | None


@dataclass(frozen=True, slots=True)
class NativeTraceMetadata:
    """Immutable bounded facts about collection, validation, and cleanup."""

    categories: tuple[str, ...]
    transfer_mode: str
    stream_format: str
    stream_compression: str
    native_buffer_size_kb: int
    read_chunk_size: int
    max_decoded_bytes: int
    max_chunks: int
    deadline_seconds: float
    completion_count: int
    completion_timing: str | None
    data_loss_occurred: bool | None
    buffer_usage_event_count: int
    invalid_buffer_usage_event_count: int
    max_buffer_percent_full: float | None
    bridge_name: str
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    sha256: str | None
    schema: str | None
    failure_category: str | None
    failure_message: str | None
    cleanup_errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NativeTraceResult:
    """Ephemeral trace bytes paired with immutable bounded metadata."""

    raw_json: bytes | None = field(repr=False)
    metadata: NativeTraceMetadata


def _failure(stage: str, error: BaseException) -> str:
    """Return a bounded stage/type code without exception text."""
    return f"{stage}:{type(error).__name__}"


def _stream_failure(
    category: str,
    message: str,
    *,
    chunks_read: int,
    decoded_bytes: int,
    eof_received: bool = False,
) -> TraceStreamResult:
    """Build an unavailable stream result without manufacturing bytes."""
    return TraceStreamResult(
        raw_bytes=None,
        chunks_read=chunks_read,
        decoded_bytes=decoded_bytes,
        eof_received=eof_received,
        sha256=None,
        failure_category=category,
        failure_message=message,
    )


def read_trace_stream(
    session: _CdpSession,
    stream_handle: str,
    *,
    config: NativeTraceConfig | None = None,
) -> TraceStreamResult:
    """Read one CDP stream under decoded-byte, chunk, and monotonic deadlines.

    The caller retains ownership of ``stream_handle`` and must close it. The
    returned raw bytes are excluded from ``repr`` and must remain ephemeral
    until a privacy projector exists. An individual synchronous CDP send can
    still be stuck, so callers must enforce an outer deadline.

    Args:
        session: Public CDP session used for ``IO.read`` calls.
        stream_handle: Handle supplied by ``Tracing.tracingComplete``.
        config: Optional finite limits; defaults to :class:`NativeTraceConfig`.

    Returns:
        Immutable bytes and bounded transport metadata. Failures use
        ``raw_bytes=None`` and a safe category/stage code.

    Raises:
        AssertionError: An enforced outer deadline interrupted a public call.
        BaseException: Non-ordinary interrupts propagate unchanged.

    Example:
        ``result = read_trace_stream(session, handle)``
    """
    limits = config or NativeTraceConfig()
    started = monotonic()
    chunks: list[bytes] = []
    chunks_read = 0
    decoded_bytes = 0
    while True:
        if monotonic() - started >= limits.deadline_seconds:
            return _stream_failure(
                "deadline",
                "deadline",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        if chunks_read >= limits.max_chunks:
            return _stream_failure(
                "chunk_limit",
                "chunk_limit",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        try:
            response = session.send(
                "IO.read",
                {"handle": stream_handle, "size": limits.read_chunk_size},
            )
        except AssertionError:
            raise
        except Exception as error:
            return _stream_failure(
                "stream_read",
                _failure("IO.read", error),
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        if monotonic() - started >= limits.deadline_seconds:
            return _stream_failure(
                "deadline",
                "deadline",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        raw_data = response.get("data")
        raw_base64 = response.get("base64Encoded", False)
        raw_eof = response.get("eof")
        if (
            not isinstance(raw_data, str)
            or not isinstance(raw_base64, bool)
            or not isinstance(raw_eof, bool)
        ):
            return _stream_failure(
                "malformed_chunk",
                "malformed_chunk",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        try:
            chunk = (
                base64.b64decode(raw_data, validate=True)
                if raw_base64
                else raw_data.encode("utf-8")
            )
        except (UnicodeEncodeError, binascii.Error, ValueError):
            return _stream_failure(
                "invalid_base64" if raw_base64 else "malformed_chunk",
                "invalid_base64" if raw_base64 else "malformed_chunk",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        chunks_read += 1
        if not chunk and not raw_eof:
            return _stream_failure(
                "empty_non_eof",
                "empty_non_eof",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
            )
        decoded_bytes += len(chunk)
        if decoded_bytes > limits.max_decoded_bytes:
            return _stream_failure(
                "decoded_size_limit",
                "decoded_size_limit",
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
                eof_received=raw_eof,
            )
        chunks.append(chunk)
        if raw_eof:
            joined = b"".join(chunks)
            return TraceStreamResult(
                raw_bytes=joined,
                chunks_read=chunks_read,
                decoded_bytes=decoded_bytes,
                eof_received=True,
                sha256=hashlib.sha256(joined).hexdigest(),
                failure_category=None,
                failure_message=None,
            )


class NativeTraceCollector:
    """Collect one bounded ReturnAsStream trace through public sync APIs.

    The collector owns its registered listeners, returned stream, and CDP
    session after ``start``. ``finish`` closes and detaches them exactly once;
    ordinary cleanup failures are retained as safe metadata. Raw JSON is
    excluded from ``repr`` and remains ephemeral pending a privacy projector.
    Public synchronous sends still require a caller-enforced outer deadline.

    Args:
        page: Public synchronous page used for the bounded completion bridge.
        session: Public CDP session transferred to collector ownership.
        config: Optional finite trace and stream limits.

    Example:
        ``collector = NativeTraceCollector(page, session)``
        ``collector.start(); result = collector.finish()``
    """

    def __init__(
        self,
        page: _Page,
        session: _CdpSession,
        *,
        config: NativeTraceConfig | None = None,
    ) -> None:
        self._page = page
        self._session = session
        self._config = config or NativeTraceConfig()
        suffix = uuid4().hex
        self._bridge_name = f"__nativeTraceCompletion_{suffix}"
        self._browser_state_name = f"__nativeTraceState_{suffix}"
        self._start_attempted = False
        self._tracing_started = False
        self._end_returned = False
        self._listeners: list[tuple[str, CdpCallback]] = []
        self._result: NativeTraceResult | None = None
        self._primary_category: str | None = None
        self._primary_message: str | None = None
        self._completion_count = 0
        self._completion_timing: str | None = None
        self._completion_stream: str | None = None
        self._completion_stream_valid = False
        self._data_loss_occurred: bool | None = None
        self._trace_format: str | None = None
        self._stream_compression: str | None = None
        self._completion_malformed = False
        self._buffer_usage_event_count = 0
        self._invalid_buffer_usage_event_count = 0
        self._max_buffer_percent_full: float | None = None
        self._poll_active = False
        self._cleanup_done = False

    def _on_tracing_complete(self, event: dict[str, object]) -> None:
        """Copy only bounded completion primitives from a CDP callback."""
        self._completion_count += 1
        if self._completion_count != 1:
            return
        self._completion_timing = (
            "after_end_return" if self._end_returned else "before_end_return"
        )
        stream = event.get("stream")
        self._completion_stream_valid = (
            isinstance(stream, str) and 0 < len(stream) <= _MAX_STREAM_HANDLE_LENGTH
        )
        if self._completion_stream_valid:
            self._completion_stream = cast("str", stream)
        else:
            self._completion_malformed = True
        if "dataLossOccurred" not in event:
            self._completion_malformed = True
        else:
            data_loss = event.get("dataLossOccurred")
            if isinstance(data_loss, bool):
                self._data_loss_occurred = data_loss
            else:
                self._completion_malformed = True
        trace_format = event.get("traceFormat")
        if trace_format is None:
            self._trace_format = None
        elif isinstance(trace_format, str):
            self._trace_format = "json" if trace_format == "json" else _UNSUPPORTED_ENUM
        else:
            self._completion_malformed = True
        compression = event.get("streamCompression")
        if compression is None:
            self._stream_compression = None
        elif isinstance(compression, str):
            self._stream_compression = (
                "none" if compression == "none" else _UNSUPPORTED_ENUM
            )
        else:
            self._completion_malformed = True

    def _on_buffer_usage(self, event: dict[str, object]) -> None:
        """Copy only finite bounded scalar usage values from a CDP callback."""
        present = False
        valid = True
        percent = event.get("percentFull")
        if "percentFull" in event:
            present = True
            valid = valid and _valid_fraction(percent)
        value = event.get("value")
        if "value" in event:
            present = True
            valid = valid and _valid_fraction(value)
        count = event.get("eventCount")
        if "eventCount" in event:
            present = True
            valid = valid and _valid_count(count)
        if not present or not valid:
            self._invalid_buffer_usage_event_count += 1
            return
        self._buffer_usage_event_count += 1
        if isinstance(percent, (int, float)) and not isinstance(percent, bool):
            normalized = float(percent)
            if (
                self._max_buffer_percent_full is None
                or normalized > self._max_buffer_percent_full
            ):
                self._max_buffer_percent_full = normalized

    def _bridge_state(self) -> dict[str, Primitive]:
        """Return the small primitive state polled by the browser."""
        return {
            "completion_count": self._completion_count,
            "completion_timing": self._completion_timing,
            "data_loss_occurred": self._data_loss_occurred,
            "buffer_usage_event_count": self._buffer_usage_event_count,
            "invalid_buffer_usage_event_count": self._invalid_buffer_usage_event_count,
            "max_buffer_percent_full": self._max_buffer_percent_full,
            "poll_active": self._poll_active,
        }

    def start(self) -> None:
        """Install callbacks and start one bounded native trace.

        Raises:
            RuntimeError: ``start`` was already attempted.
            ValueError: The native trace buffer does not fit the decoded cap.
            Exception: A public bridge or ``Tracing.start`` call failed; the
                original exception is preserved.
            BaseException: Interrupts propagate after best-effort cleanup.
        """
        if self._start_attempted:
            raise RuntimeError("start may be called only once")
        self._start_attempted = True
        if self._config.native_buffer_size_kb * 1024 >= self._config.max_decoded_bytes:
            error = ValueError(
                "native_buffer_size_kb must be smaller than max_decoded_bytes"
            )
            self._remember_failure("configuration", _failure("configuration", error))
            raise error
        try:
            self._session.on("Tracing.tracingComplete", self._on_tracing_complete)
            self._listeners.append(
                ("Tracing.tracingComplete", self._on_tracing_complete)
            )
            self._session.on("Tracing.bufferUsage", self._on_buffer_usage)
            self._listeners.append(("Tracing.bufferUsage", self._on_buffer_usage))
        except BaseException:
            self._best_effort_cleanup(None)
            raise
        try:
            self._page.expose_function(self._bridge_name, self._bridge_state)
        except AssertionError:
            self._best_effort_cleanup(None)
            raise
        except Exception as error:
            self._remember_failure("bridge_expose", _failure("expose_function", error))
            raise
        except BaseException:
            self._best_effort_cleanup(None)
            raise
        try:
            self._session.send(
                "Tracing.start",
                {
                    "transferMode": "ReturnAsStream",
                    "streamFormat": "json",
                    "streamCompression": "none",
                    "bufferUsageReportingInterval": 1000,
                    "traceConfig": {
                        "recordMode": "recordUntilFull",
                        "includedCategories": list(_CATEGORIES),
                        "traceBufferSizeInKb": self._config.native_buffer_size_kb,
                    },
                },
            )
        except AssertionError:
            self._best_effort_cleanup(None)
            raise
        except Exception as error:
            self._remember_failure("tracing_start", _failure("Tracing.start", error))
            raise
        except BaseException:
            self._best_effort_cleanup(None)
            raise
        self._tracing_started = True

    def finish(self) -> NativeTraceResult:
        """Stop, validate, and clean up once.

        Returns:
            The immutable cached result. Raw JSON is ``None`` on a primary
            failure; ordinary cleanup failures remain secondary metadata.

        Raises:
            RuntimeError: ``start`` has not been attempted.
            AssertionError: An enforced outer deadline interrupted a public call.
            BaseException: Non-ordinary interrupts propagate after best-effort
                cleanup. Repeated successful calls return the cached result.
        """
        if not self._start_attempted:
            raise RuntimeError("start must be called before finish")
        if self._result is not None:
            return self._result
        try:
            return self._finish_once()
        except BaseException:
            self._best_effort_cleanup(self._completion_stream)
            raise

    def _finish_once(self) -> NativeTraceResult:
        """Run the single mutable finish pass behind the interrupt guard."""
        stream_result: TraceStreamResult | None = None
        raw_json: bytes | None = None
        schema: str | None = None
        stream_to_close: str | None = None
        cleanup_errors: list[str] = []
        if self._tracing_started:
            try:
                self._session.send("Tracing.end")
                self._end_returned = True
            except AssertionError:
                self._best_effort_cleanup(self._completion_stream)
                raise
            except Exception as error:
                self._remember_failure("tracing_end", _failure("Tracing.end", error))
            except BaseException:
                self._best_effort_cleanup(self._completion_stream)
                raise

            if self._primary_category is None:
                try:
                    self._start_browser_poll()
                except AssertionError:
                    self._best_effort_cleanup(self._completion_stream)
                    raise
                except Exception as error:
                    self._remember_failure("poll_evaluate", _failure("evaluate", error))
                except BaseException:
                    self._best_effort_cleanup(self._completion_stream)
                    raise
            if self._primary_category is None:
                try:
                    self._wait_for_completion()
                except AssertionError:
                    self._best_effort_cleanup(self._completion_stream)
                    raise
                except Exception as error:
                    self._remember_failure(
                        "completion_wait", _failure("wait_for_function", error)
                    )
                except BaseException:
                    self._best_effort_cleanup(self._completion_stream)
                    raise
            if self._primary_category is None:
                try:
                    self._read_browser_poll_state()
                except AssertionError:
                    self._best_effort_cleanup(self._completion_stream)
                    raise
                except Exception as error:
                    self._remember_failure(
                        "bridge_poll", _failure("bridge_poll", error)
                    )
                except BaseException:
                    self._best_effort_cleanup(self._completion_stream)
                    raise

        if self._completion_stream_valid:
            stream_to_close = self._completion_stream
        if self._primary_category is None:
            self._classify_completion()
        if self._primary_category is None and stream_to_close is not None:
            try:
                stream_result = read_trace_stream(
                    self._session,
                    stream_to_close,
                    config=self._config,
                )
            except BaseException:
                self._best_effort_cleanup(stream_to_close)
                raise
            if stream_result.failure_category is not None:
                self._remember_failure(
                    stream_result.failure_category,
                    stream_result.failure_message or stream_result.failure_category,
                )
            else:
                raw_json = stream_result.raw_bytes
                assert raw_json is not None
                validation = _validate_trace_json(raw_json)
                if validation is None:
                    schema = "traceEvents"
                else:
                    self._remember_failure(validation, validation)
                    raw_json = None

        self._poll_active = False
        cleanup_errors.extend(self._cleanup(stream_to_close))
        self._classify_completion()

        if self._primary_category is not None:
            raw_json = None
            schema = None
        chunks_read = stream_result.chunks_read if stream_result is not None else 0
        decoded_bytes = stream_result.decoded_bytes if stream_result is not None else 0
        eof_received = (
            stream_result.eof_received if stream_result is not None else False
        )
        digest = (
            stream_result.sha256 if raw_json is not None and stream_result else None
        )
        metadata = NativeTraceMetadata(
            categories=_CATEGORIES,
            transfer_mode="ReturnAsStream",
            stream_format="json",
            stream_compression="none",
            native_buffer_size_kb=self._config.native_buffer_size_kb,
            read_chunk_size=self._config.read_chunk_size,
            max_decoded_bytes=self._config.max_decoded_bytes,
            max_chunks=self._config.max_chunks,
            deadline_seconds=float(self._config.deadline_seconds),
            completion_count=self._completion_count,
            completion_timing=self._completion_timing,
            data_loss_occurred=self._data_loss_occurred,
            buffer_usage_event_count=self._buffer_usage_event_count,
            invalid_buffer_usage_event_count=self._invalid_buffer_usage_event_count,
            max_buffer_percent_full=self._max_buffer_percent_full,
            bridge_name=self._bridge_name,
            chunks_read=chunks_read,
            decoded_bytes=decoded_bytes,
            eof_received=eof_received,
            sha256=digest,
            schema=schema,
            failure_category=self._primary_category,
            failure_message=self._primary_message,
            cleanup_errors=tuple(cleanup_errors),
        )
        self._result = NativeTraceResult(raw_json=raw_json, metadata=metadata)
        return self._result

    def _remember_failure(self, category: str, message: str) -> None:
        """Keep the first failure; cleanup errors are recorded separately."""
        if self._primary_category is None:
            self._primary_category = category
            self._primary_message = message

    def _start_browser_poll(self) -> None:
        """Start an awaited, self-scheduling poll only after tracing ends."""
        self._poll_active = True
        self._page.evaluate(
            """names => {
              window[names.state] = {
                completion_count: 0,
                bridge_error: null,
              };
              const poll = async () => {
                try {
                  window[names.state] = await window[names.getter]();
                } catch (_error) {
                  window[names.state] = {
                    completion_count: 0,
                    bridge_error: "Error",
                    poll_active: false,
                  };
                  return;
                }
                if (window[names.state].poll_active
                    && window[names.state].completion_count < 1) {
                  setTimeout(poll, 0);
                }
              };
              void poll();
            }""",
            {"getter": self._bridge_name, "state": self._browser_state_name},
        )

    def _wait_for_completion(self) -> None:
        """Wait with a synchronous predicate and an explicit finite bound."""
        self._page.wait_for_function(
            """name => (
              (window[name]?.completion_count || 0) >= 1
              || typeof window[name]?.bridge_error === "string"
            )""",
            arg=self._browser_state_name,
            timeout=float(self._config.deadline_seconds) * 1000,
            polling=10,
        )

    def _read_browser_poll_state(self) -> None:
        """Promote a fixed browser-poll error without retaining private text."""
        raw_state = self._page.evaluate(
            """name => ({
              bridge_error: window[name]?.bridge_error === "Error" ? "Error" : null,
            })""",
            self._browser_state_name,
        )
        if raw_state is None:
            return
        if not isinstance(raw_state, dict):
            self._remember_failure("bridge_poll", "bridge_poll:Error")
            return
        state = cast("dict[object, object]", raw_state)
        if state.get("bridge_error") == "Error":
            self._remember_failure("bridge_poll", "bridge_poll:Error")

    def _classify_completion(self) -> None:
        """Validate the one completion event before any stream read."""
        if self._completion_count == 0:
            self._remember_failure("completion_missing", "completion_missing")
            return
        if self._completion_count != 1:
            self._remember_failure("completion_duplicate", "completion_duplicate")
            return
        if self._completion_malformed:
            category = (
                "malformed_stream"
                if not self._completion_stream_valid
                else "malformed_completion"
            )
            self._remember_failure(category, category)
            return
        if self._data_loss_occurred:
            self._remember_failure("data_loss", "data_loss")
            return
        trace_format = self._trace_format or "json"
        if trace_format != "json":
            self._remember_failure("unsupported_format", "unsupported_format")
            return
        compression = self._stream_compression or "none"
        if compression != "none":
            self._remember_failure("unsupported_compression", "unsupported_compression")

    def _cleanup(self, stream_handle: str | None) -> tuple[str, ...]:
        """Close and detach once, preserving any interrupt until cleanup ends."""
        if self._cleanup_done:
            return ()
        self._cleanup_done = True
        cleanup_errors: list[str] = []
        interrupt: BaseException | None = None
        if stream_handle is not None:
            try:
                self._session.send("IO.close", {"handle": stream_handle})
            except AssertionError as error:
                interrupt = error
            except Exception as error:
                cleanup_errors.append(_failure("IO.close", error))
            except (KeyboardInterrupt, SystemExit, GeneratorExit) as error:
                interrupt = error
        for event, callback in self._listeners:
            try:
                self._session.remove_listener(event, callback)
            except AssertionError as error:
                if interrupt is None:
                    interrupt = error
            except Exception as error:
                cleanup_errors.append(_failure("remove_listener", error))
            except (KeyboardInterrupt, SystemExit, GeneratorExit) as error:
                if interrupt is None:
                    interrupt = error
        self._listeners.clear()
        try:
            self._session.detach()
        except AssertionError as error:
            if interrupt is None:
                interrupt = error
        except Exception as error:
            cleanup_errors.append(_failure("detach", error))
        except (KeyboardInterrupt, SystemExit, GeneratorExit) as error:
            if interrupt is None:
                interrupt = error
        if interrupt is not None:
            raise interrupt
        return tuple(cleanup_errors)

    def _best_effort_cleanup(self, stream_handle: str | None) -> None:
        """Attempt cleanup while an interrupt remains the primary exception."""
        self._poll_active = False
        try:
            self._cleanup(stream_handle)
        except (Exception, KeyboardInterrupt, SystemExit, GeneratorExit):
            return


def _valid_fraction(value: object) -> bool:
    """Return whether a CDP fraction is finite and inside its schema range."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0 <= value <= 1
    if isinstance(value, float):
        return math.isfinite(value) and 0 <= value <= 1
    return False


def _valid_count(value: object) -> bool:
    """Return whether an approximate CDP count is finite and safely bounded."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0 <= value <= _MAX_SAFE_INTEGER
    if isinstance(value, float):
        return math.isfinite(value) and 0 <= value <= _MAX_SAFE_INTEGER
    return False


def _validate_trace_json(
    raw_json: bytes,
) -> Literal["invalid_utf8", "invalid_json", "invalid_schema"] | None:
    """Validate framing only; native event schemas belong to a future projector."""
    try:
        text = raw_json.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid_utf8"

    def reject_constant(_value: str) -> object:
        raise ValueError("non-finite JSON constant")

    try:
        payload: object = json.loads(text, parse_constant=reject_constant)
    except (json.JSONDecodeError, ValueError):
        return "invalid_json"
    if not isinstance(payload, dict):
        return "invalid_schema"
    mapping = cast("dict[object, object]", payload)
    if not all(isinstance(key, str) for key in mapping):
        return "invalid_schema"
    trace_events = mapping.get("traceEvents")
    if not isinstance(trace_events, list):
        return "invalid_schema"
    return None
