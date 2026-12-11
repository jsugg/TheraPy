"""Pure contracts for the ephemeral, bounded native-trace collector."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib
import importlib.util
import json
import math
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Final, Protocol, cast

import pytest

_MODULE: Final = "tests.utils.native_trace"
_CATEGORIES: Final = (
    "disabled-by-default-mediastream",
    "blink.user_timing",
)
_VALID_TRACE: Final = b'{"traceEvents":[]}'

type CdpCallback = Callable[[dict[str, object]], None]
type Primitive = str | int | float | bool | None


class _Metadata(Protocol):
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


class _TraceResult(Protocol):
    raw_json: bytes | None
    metadata: _Metadata


class _Collector(Protocol):
    def start(self) -> None: ...

    def finish(self) -> _TraceResult: ...


class _CollectorFactory(Protocol):
    def __call__(
        self,
        page: object,
        session: object,
        *,
        config: object | None = None,
    ) -> _Collector: ...


class _ConfigFactory(Protocol):
    def __call__(self, **kwargs: object) -> object: ...


class _StreamResult(Protocol):
    raw_bytes: bytes | None
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    sha256: str | None
    failure_category: str | None
    failure_message: str | None


class _StreamReader(Protocol):
    def __call__(
        self,
        session: object,
        stream_handle: str,
        *,
        config: object | None = None,
    ) -> _StreamResult: ...


class _NativeTraceModule(Protocol):
    NativeTraceCollector: _CollectorFactory
    NativeTraceConfig: _ConfigFactory
    read_trace_stream: _StreamReader
    monotonic: Callable[[], float]


class _Bomb:
    """Fail if a completion callback copies or renders unrelated payload data."""

    def __copy__(self) -> object:
        raise AssertionError("completion callback copied an unrelated value")

    def __deepcopy__(self, _memo: object) -> object:
        raise AssertionError("completion callback deep-copied an unrelated value")

    def __repr__(self) -> str:
        raise AssertionError("completion callback rendered an unrelated value")


class _FakeCdp:
    """Public CDP-session surface with deterministic completion and stream input."""

    def __init__(
        self,
        responses: list[dict[str, object]],
        *,
        completion: str = "early",
        completion_event: dict[str, object] | None = None,
        close_error: str | None = None,
        detach_error: str | None = None,
        command_errors: dict[str, RuntimeError] | None = None,
        duplicate_during: str | None = None,
        on_io_read: Callable[[], None] | None = None,
    ) -> None:
        self.responses = list(responses)
        self.completion = completion
        self.completion_event = completion_event or {
            "stream": "trace-stream",
            "dataLossOccurred": False,
            "traceFormat": "json",
            "streamCompression": "none",
        }
        self.close_error = close_error
        self.detach_error = detach_error
        self.command_errors = command_errors or {}
        self.duplicate_during = duplicate_during
        self.on_io_read = on_io_read
        self.listeners: dict[str, list[CdpCallback]] = {}
        self.registrations: list[str] = []
        self.commands: list[tuple[str, dict[str, object] | None]] = []
        self.close_calls = 0
        self.detach_calls = 0
        self.remove_listener_calls: list[str] = []
        self.lifecycle: list[str] = []
        self.inside_callback = False
        self.detached = False

    def on(self, event: str, callback: CdpCallback) -> None:
        assert not self.detached
        self.listeners.setdefault(event, []).append(callback)
        self.registrations.append(event)
        self.lifecycle.append(f"on:{event}")

    def remove_listener(self, event: str, callback: CdpCallback) -> None:
        self.listeners[event].remove(callback)
        if not self.listeners[event]:
            del self.listeners[event]
        self.remove_listener_calls.append(event)
        self.lifecycle.append(f"remove:{event}")

    def emit(self, event: str, payload: dict[str, object]) -> None:
        if self.detached:
            return
        for callback in tuple(self.listeners.get(event, [])):
            self.inside_callback = True
            try:
                callback(payload)
            finally:
                self.inside_callback = False

    def emit_completion(self) -> None:
        repeats = 2 if self.completion == "duplicate" else 1
        for _ in range(repeats):
            self.emit("Tracing.tracingComplete", self.completion_event)

    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]:
        assert not self.inside_callback, "CDP callback made a reentrant CDP call"
        self.commands.append((method, params))
        if method in self.command_errors:
            raise self.command_errors[method]
        if method == "Tracing.end":
            if self.completion in {"early", "duplicate"}:
                self.emit_completion()
            return {}
        if method == "IO.read":
            assert params == {"handle": "trace-stream", "size": 65_536}
            assert self.responses, "collector read beyond the supplied fake stream"
            if self.on_io_read is not None:
                self.on_io_read()
            if self.duplicate_during == method:
                self.duplicate_during = None
                self.emit_completion()
            return self.responses.pop(0)
        if method == "IO.close":
            if self.duplicate_during == method:
                self.duplicate_during = None
                self.emit_completion()
            self.close_calls += 1
            if self.close_error is not None:
                raise RuntimeError(self.close_error)
        return {}

    def detach(self) -> None:
        assert not self.inside_callback, "CDP callback detached reentrantly"
        self.detach_calls += 1
        self.lifecycle.append("detach")
        if self.detach_error is not None:
            raise RuntimeError(self.detach_error)
        self.detached = True
        self.listeners.clear()


class _FakePage:
    """Public page surface that records the completion bridge shape."""

    def __init__(
        self,
        session: _FakeCdp,
        *,
        expose_error: RuntimeError | None = None,
        evaluate_error: RuntimeError | None = None,
        wait_error: RuntimeError | None = None,
    ) -> None:
        self.session = session
        self.expose_error = expose_error
        self.evaluate_error = evaluate_error
        self.wait_error = wait_error
        self.exposed: dict[str, Callable[[], dict[str, Primitive]]] = {}
        self.evaluations: list[tuple[str, object | None]] = []
        self.wait_calls: list[
            tuple[str, object | None, float | None, float | str | None]
        ] = []

    def expose_function(
        self, name: str, callback: Callable[[], dict[str, Primitive]]
    ) -> None:
        assert not self.session.inside_callback, "callback reentered the page"
        if self.expose_error is not None:
            raise self.expose_error
        assert name not in self.exposed
        self.exposed[name] = callback

    def evaluate(self, expression: str, arg: object | None = None) -> object:
        assert not self.session.inside_callback, "callback reentered the page"
        self.evaluations.append((expression, arg))
        if self.evaluate_error is not None and "setTimeout" in expression:
            raise self.evaluate_error
        return None

    def wait_for_function(
        self,
        expression: str,
        *,
        arg: object | None = None,
        timeout: float | None = None,
        polling: float | str | None = None,
    ) -> object:
        assert "async" not in expression
        self.wait_calls.append((expression, arg, timeout, polling))
        if self.wait_error is not None:
            raise self.wait_error
        if self.session.completion == "late":
            self.session.emit_completion()
        return object()


def _native_trace() -> _NativeTraceModule:
    """Import the implementation lazily so a missing module is a test RED."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    module = importlib.import_module(_MODULE)
    return cast("_NativeTraceModule", module)


def _chunk(data: bytes, *, base64_encoded: bool, eof: bool) -> dict[str, object]:
    """Build one public ``IO.read`` response."""
    encoded = (
        base64.b64encode(data).decode("ascii") if base64_encoded else data.decode()
    )
    return {"data": encoded, "base64Encoded": base64_encoded, "eof": eof}


def _collector(
    session: _FakeCdp,
    *,
    config: object | None = None,
    page: _FakePage | None = None,
) -> tuple[_Collector, _FakePage]:
    module = _native_trace()
    owned_page = page or _FakePage(session)
    return (
        module.NativeTraceCollector(owned_page, session, config=config),
        owned_page,
    )


def _assert_listener_cleanup_precedes_detach(session: _FakeCdp) -> None:
    """Require explicit listener cleanup before the public detach attempt."""
    assert session.detach_calls == 1
    if session.registrations:
        assert sorted(session.remove_listener_calls) == sorted(session.registrations)
        detach_index = session.lifecycle.index("detach")
        for event in session.registrations:
            assert session.lifecycle.index(f"remove:{event}") < detach_index
    else:
        assert session.remove_listener_calls == []


def _bridge_states(page: _FakePage) -> dict[str, dict[str, Primitive]]:
    """Copy the bounded primitive state visible through exposed getters."""
    return {name: dict(getter()) for name, getter in page.exposed.items()}


@pytest.mark.parametrize("base64_encoded", [False, True])
def test_public_stream_reader_returns_plain_or_base64_bytes(
    base64_encoded: bool,
) -> None:
    """The bounded reader decodes both documented ``IO.read`` representations."""
    module = _native_trace()
    session = _FakeCdp(
        [
            _chunk(b'{"trace', base64_encoded=base64_encoded, eof=False),
            _chunk(b'Events":[]}', base64_encoded=base64_encoded, eof=True),
        ]
    )

    result = module.read_trace_stream(session, "trace-stream")

    assert result.raw_bytes == _VALID_TRACE
    assert result.chunks_read == 2
    assert result.decoded_bytes == len(_VALID_TRACE)
    assert result.eof_received is True
    assert result.sha256 == hashlib.sha256(_VALID_TRACE).hexdigest()
    assert result.failure_category is None
    assert session.close_calls == 0


@pytest.mark.parametrize(
    ("response", "failure_category"),
    [
        ({"data": "", "base64Encoded": False, "eof": False}, "empty_non_eof"),
        ({"data": "***", "base64Encoded": True, "eof": True}, "invalid_base64"),
        ({"data": 7, "base64Encoded": False, "eof": True}, "malformed_chunk"),
        ({"data": "missing eof", "base64Encoded": False}, "malformed_chunk"),
        ({"data": "x", "base64Encoded": False, "eof": "yes"}, "malformed_chunk"),
        ({"data": "eA==", "base64Encoded": "yes", "eof": True}, "malformed_chunk"),
    ],
)
def test_public_stream_reader_rejects_malformed_chunks(
    response: dict[str, object], failure_category: str
) -> None:
    """Malformed transport data is unavailable, never an empty completed trace."""
    module = _native_trace()
    result = module.read_trace_stream(_FakeCdp([response]), "trace-stream")

    assert result.raw_bytes is None
    assert result.failure_category == failure_category
    assert result.failure_message


@pytest.mark.parametrize(
    ("responses", "bound", "failure_category"),
    [
        (
            [{"data": "12345", "base64Encoded": False, "eof": True}],
            "bytes",
            "decoded_size_limit",
        ),
        (
            [
                {"data": "a", "base64Encoded": False, "eof": False},
                {"data": "b", "base64Encoded": False, "eof": False},
            ],
            "chunks",
            "chunk_limit",
        ),
        (
            [{"data": "a", "base64Encoded": False, "eof": True}],
            "deadline",
            "deadline",
        ),
    ],
)
def test_public_stream_reader_enforces_every_finite_bound(
    responses: list[dict[str, object]],
    bound: str,
    failure_category: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Byte, chunk, and wall-clock exhaustion each produce explicit metadata."""
    module = _native_trace()
    if bound == "bytes":
        config = module.NativeTraceConfig(max_decoded_bytes=4)
    elif bound == "chunks":
        config = module.NativeTraceConfig(max_chunks=1)
    else:
        assert bound == "deadline"
        clock_calls = 0

        def scripted_monotonic() -> float:
            nonlocal clock_calls
            clock_calls += 1
            return 0.0 if clock_calls == 1 else 2.0

        monkeypatch.setattr(module, "monotonic", scripted_monotonic)
        config = module.NativeTraceConfig(deadline_seconds=1.0)
    result = module.read_trace_stream(
        _FakeCdp(responses), "trace-stream", config=config
    )

    assert result.raw_bytes is None
    assert result.failure_category == failure_category


def test_public_stream_reader_rechecks_deadline_after_a_positive_io_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An EOF response arriving after its deadline cannot become available bytes."""
    module = _native_trace()
    clock = {"now": 0.0}

    def scripted_monotonic() -> float:
        return clock["now"]

    def advance_during_read() -> None:
        clock["now"] = 2.0

    monkeypatch.setattr(module, "monotonic", scripted_monotonic)
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        on_io_read=advance_during_read,
    )
    config = module.NativeTraceConfig(deadline_seconds=1.0)

    result = module.read_trace_stream(session, "trace-stream", config=config)

    assert [method for method, _params in session.commands].count("IO.read") == 1
    assert result.raw_bytes is None
    assert result.failure_category == "deadline"
    assert result.eof_received is False


def test_start_uses_only_registered_categories_and_a_bounded_public_bridge() -> None:
    """Start installs one non-reentrant primitive bridge and the narrow trace config."""
    module = _native_trace()
    config = module.NativeTraceConfig(native_buffer_size_kb=1024)
    session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    collector, page = _collector(session, config=config)
    other_session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    other_collector, other_page = _collector(other_session, config=config)

    collector.start()
    other_collector.start()
    session.emit(
        "Tracing.bufferUsage",
        {
            "percentFull": 0.25,
            "eventCount": 12,
            "value": 0.25,
            "unrelated": _Bomb(),
        },
    )
    start_params = next(
        params for method, params in session.commands if method == "Tracing.start"
    )
    assert start_params is not None
    assert start_params == {
        "transferMode": "ReturnAsStream",
        "streamFormat": "json",
        "streamCompression": "none",
        "bufferUsageReportingInterval": 1000,
        "traceConfig": {
            "recordMode": "recordUntilFull",
            "includedCategories": list(_CATEGORIES),
            "traceBufferSizeInKb": 1024,
        },
    }
    assert len(page.exposed) == 1
    assert page.exposed.keys() != other_page.exposed.keys()
    bridge_name, getter = next(iter(page.exposed.items()))
    assert bridge_name.startswith("__nativeTraceCompletion_")
    state = getter()
    assert state
    assert all(
        isinstance(value, (str, int, float, bool)) or value is None
        for value in state.values()
    )
    assert state["buffer_usage_event_count"] == 1
    assert state["max_buffer_percent_full"] == 0.25
    assert len(json.dumps(state)) < 1024
    poll_source = "\n".join(expression for expression, _arg in page.evaluations)
    assert "setTimeout" not in poll_source
    assert "await" not in poll_source


@pytest.mark.parametrize("completion", ["early", "late"])
def test_finish_accepts_either_real_completion_order(completion: str) -> None:
    """Completion before or after ``Tracing.end`` returns is equally valid."""
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        completion=completion,
    )
    collector, page = _collector(session)
    collector.start()
    evaluations_before_finish = len(page.evaluations)

    result = collector.finish()

    assert result.raw_json == _VALID_TRACE
    assert result.metadata.failure_category is None
    assert result.metadata.completion_count == 1
    assert result.metadata.data_loss_occurred is False
    assert result.metadata.completion_timing in {
        "before_end_return",
        "after_end_return",
    }
    assert result.metadata.eof_received is True
    assert result.metadata.schema == "traceEvents"
    assert result.metadata.sha256 == hashlib.sha256(_VALID_TRACE).hexdigest()
    assert result.metadata.buffer_usage_event_count == 0
    assert result.metadata.max_buffer_percent_full is None
    poll_source = "\n".join(
        expression for expression, _arg in page.evaluations[evaluations_before_finish:]
    )
    assert "setTimeout" in poll_source
    assert "await" in poll_source
    assert len(page.wait_calls) == 1
    predicate, _arg, timeout, _polling = page.wait_calls[0]
    assert "async" not in predicate
    assert timeout is not None
    assert 0 < timeout <= 10_000
    assert session.close_calls == 1
    assert session.detach_calls == 1


@pytest.mark.parametrize(
    ("completion", "failure_category", "expected_count"),
    [("missing", "completion_missing", 0), ("duplicate", "completion_duplicate", 2)],
)
def test_missing_or_duplicate_completion_is_not_reported_as_complete(
    completion: str, failure_category: str, expected_count: int
) -> None:
    """Exactly one completion callback is required through listener detach."""
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        completion=completion,
    )
    collector, _page = _collector(session)
    collector.start()

    result = collector.finish()

    assert result.raw_json is None
    assert result.metadata.failure_category == failure_category
    assert result.metadata.completion_count == expected_count
    assert session.close_calls == (1 if completion == "duplicate" else 0)
    assert session.detach_calls == 1


@pytest.mark.parametrize("duplicate_during", ["IO.read", "IO.close"])
def test_completion_duplicated_during_stream_io_invalidates_cached_raw_result(
    duplicate_during: str,
) -> None:
    """A second completion before listener removal invalidates otherwise valid raw."""
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        duplicate_during=duplicate_during,
    )
    collector, _page = _collector(session)
    collector.start()

    result = collector.finish()

    assert [method for method, _params in session.commands].count("IO.read") == 1
    assert result.metadata.completion_count == 2
    assert result.raw_json is None
    assert result.metadata.schema is None
    assert result.metadata.sha256 is None
    assert result.metadata.failure_category == "completion_duplicate"
    assert result.metadata.failure_message == "completion_duplicate"
    assert session.close_calls == 1
    _assert_listener_cleanup_precedes_detach(session)
    assert collector.finish() is result


@pytest.mark.parametrize(
    ("completion_event", "failure_category"),
    [
        (
            {
                "stream": "trace-stream",
                "dataLossOccurred": True,
                "traceFormat": "json",
                "streamCompression": "none",
            },
            "data_loss",
        ),
        (
            {
                "stream": "trace-stream",
                "dataLossOccurred": False,
                "traceFormat": "proto",
                "streamCompression": "none",
            },
            "unsupported_format",
        ),
        (
            {
                "stream": "trace-stream",
                "dataLossOccurred": False,
                "traceFormat": "json",
                "streamCompression": "gzip",
            },
            "unsupported_compression",
        ),
        (
            {
                "stream": 7,
                "dataLossOccurred": False,
                "traceFormat": "json",
                "streamCompression": "none",
            },
            "malformed_stream",
        ),
        (
            {
                "stream": "trace-stream",
                "traceFormat": "json",
                "streamCompression": "none",
            },
            "malformed_completion",
        ),
        (
            {
                "stream": "trace-stream",
                "dataLossOccurred": "no",
                "traceFormat": "json",
                "streamCompression": "none",
            },
            "malformed_completion",
        ),
        (
            {
                "dataLossOccurred": False,
                "traceFormat": "json",
                "streamCompression": "none",
            },
            "malformed_stream",
        ),
        (
            {
                "stream": "s" * 513,
                "dataLossOccurred": False,
                "traceFormat": "json",
                "streamCompression": "none",
            },
            "malformed_stream",
        ),
    ],
)
def test_completion_contract_failures_are_explicitly_unavailable(
    completion_event: dict[str, object], failure_category: str
) -> None:
    """Loss, format, compression, and stream failures never manufacture raw JSON."""
    completion_event["unrelated"] = _Bomb()
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        completion_event=completion_event,
    )
    collector, page = _collector(session)
    collector.start()

    result = collector.finish()

    assert result.raw_json is None
    assert result.metadata.failure_category == failure_category
    assert result.metadata.failure_message
    if failure_category == "data_loss":
        assert result.metadata.data_loss_occurred is True
    expected_close_calls = 0 if failure_category == "malformed_stream" else 1
    assert session.close_calls == expected_close_calls
    assert session.detach_calls == 1
    bridge_state = next(iter(page.exposed.values()))()
    assert all(
        isinstance(value, (str, int, bool)) or value is None
        for value in bridge_state.values()
    )


def test_absent_optional_completion_fields_use_requested_json_none_defaults() -> None:
    """Omitted optional format fields inherit only the explicitly requested modes."""
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        completion_event={
            "stream": "trace-stream",
            "dataLossOccurred": False,
        },
    )
    collector, _page = _collector(session)
    collector.start()

    result = collector.finish()

    assert result.raw_json == _VALID_TRACE
    assert result.metadata.failure_category is None
    assert result.metadata.stream_format == "json"
    assert result.metadata.stream_compression == "none"


@pytest.mark.parametrize(
    ("field", "failure_category"),
    [
        ("traceFormat", "unsupported_format"),
        ("streamCompression", "unsupported_compression"),
    ],
)
def test_oversized_completion_enum_is_not_retained_but_remains_unsupported(
    field: str, failure_category: str
) -> None:
    """Private enum text is bounded before finish without hiding its category."""
    private_value = "private-enum-" + "x" * 2035
    completion_event: dict[str, object] = {
        "stream": "trace-stream",
        "dataLossOccurred": False,
        "traceFormat": "json",
        "streamCompression": "none",
    }
    completion_event[field] = private_value
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        completion="missing",
        completion_event=completion_event,
    )
    collector, _page = _collector(session)
    collector.start()
    session.emit_completion()

    # The callback-owned field is observable only before finish normalizes metadata.
    retained = vars(collector)
    retained_value = (
        retained["_trace_format"]
        if field == "traceFormat"
        else retained["_stream_compression"]
    )
    bridge_name = retained["_bridge_name"]
    assert isinstance(bridge_name, str)
    assert bridge_name.startswith("__nativeTraceCompletion_")
    retained_is_string = isinstance(retained_value, str)
    assert retained_is_string
    retained_length = len(retained_value)
    assert retained_length <= 512

    result = collector.finish()

    assert result.raw_json is None
    assert result.metadata.failure_category == failure_category
    assert result.metadata.failure_message == failure_category
    assert private_value not in repr(result.metadata)
    assert session.close_calls == 1
    _assert_listener_cleanup_precedes_detach(session)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_decoded_bytes", 0),
        ("max_chunks", 0),
        ("deadline_seconds", 0.0),
        ("deadline_seconds", float("inf")),
        ("deadline_seconds", float("nan")),
        ("read_chunk_size", 0),
        ("native_buffer_size_kb", 0),
    ],
)
def test_configuration_rejects_nonpositive_or_nonfinite_limits(
    field: str, value: int | float
) -> None:
    """Every external resource ceiling must be finite and strictly positive."""
    module = _native_trace()

    with pytest.raises(ValueError, match=field):
        module.NativeTraceConfig(**{field: value})


def test_native_buffer_must_fit_cap_only_when_starting_native_tracing() -> None:
    """A tiny reader cap remains usable, while native start rejects incoherent memory."""
    module = _native_trace()
    config = module.NativeTraceConfig(
        max_decoded_bytes=4,
        native_buffer_size_kb=32,
    )
    reader_result = module.read_trace_stream(
        _FakeCdp([{"data": "12345", "base64Encoded": False, "eof": True}]),
        "trace-stream",
        config=config,
    )
    assert reader_result.failure_category == "decoded_size_limit"

    collector, _page = _collector(_FakeCdp([]), config=config)
    with pytest.raises(ValueError, match="native_buffer_size_kb"):
        collector.start()


@pytest.mark.parametrize(
    ("stage", "failure_category", "failure_code"),
    [
        ("Tracing.start", "tracing_start", "Tracing.start:RuntimeError"),
        ("expose_function", "bridge_expose", "expose_function:RuntimeError"),
    ],
)
def test_start_failure_raises_original_but_finish_cleans_without_masking(
    stage: str, failure_category: str, failure_code: str
) -> None:
    """A public start failure remains the raised object and still has safe cleanup."""
    failure = RuntimeError("private start sentinel")
    session = _FakeCdp(
        [],
        command_errors={"Tracing.start": failure} if stage == "Tracing.start" else None,
        detach_error="secondary detach sentinel",
    )
    page = _FakePage(
        session,
        expose_error=failure if stage == "expose_function" else None,
    )
    collector, _page = _collector(session, page=page)

    with pytest.raises(RuntimeError, match="private start sentinel") as observed:
        collector.start()
    assert observed.value is failure

    result = collector.finish()
    assert result.raw_json is None
    assert result.metadata.failure_category == failure_category
    assert result.metadata.failure_message == failure_code
    assert "private start sentinel" not in repr(result.metadata)
    assert result.metadata.cleanup_errors == ("detach:RuntimeError",)
    assert session.detach_calls == 1
    start_succeeded = stage != "Tracing.start" and any(
        method == "Tracing.start" for method, _params in session.commands
    )
    expected_end_calls = 1 if start_succeeded else 0
    assert [method for method, _params in session.commands].count(
        "Tracing.end"
    ) == expected_end_calls
    _assert_listener_cleanup_precedes_detach(session)
    before_emit = _bridge_states(page)
    session.emit("Tracing.tracingComplete", session.completion_event)
    session.emit("Tracing.bufferUsage", {"percentFull": 0.75})
    assert _bridge_states(page) == before_emit
    assert collector.finish() is result


@pytest.mark.parametrize(
    ("stage", "failure_category", "failure_code"),
    [
        ("Tracing.end", "tracing_end", "Tracing.end:RuntimeError"),
        ("poll_evaluate", "poll_evaluate", "evaluate:RuntimeError"),
        ("completion_wait", "completion_wait", "wait_for_function:RuntimeError"),
        ("IO.read", "stream_read", "IO.read:RuntimeError"),
    ],
)
def test_finish_public_api_failures_are_unavailable_and_cleanup_is_secondary(
    stage: str, failure_category: str, failure_code: str
) -> None:
    """Each public finish boundary records a bounded stage/type failure and cleans."""
    failure = RuntimeError("private finish sentinel")
    session = _FakeCdp(
        [_chunk(_VALID_TRACE, base64_encoded=False, eof=True)],
        command_errors={stage: failure}
        if stage in {"Tracing.end", "IO.read"}
        else None,
        close_error="secondary close sentinel",
        detach_error="secondary detach sentinel",
    )
    page = _FakePage(
        session,
        evaluate_error=failure if stage == "poll_evaluate" else None,
        wait_error=failure if stage == "completion_wait" else None,
    )
    collector, _page = _collector(session, page=page)
    collector.start()

    result = collector.finish()

    assert result.raw_json is None
    assert result.metadata.failure_category == failure_category
    assert result.metadata.failure_message == failure_code
    assert "private finish sentinel" not in repr(result.metadata)
    expected_cleanup = (
        ("detach:RuntimeError",)
        if stage == "Tracing.end"
        else ("IO.close:RuntimeError", "detach:RuntimeError")
    )
    assert result.metadata.cleanup_errors == expected_cleanup
    assert session.close_calls == (0 if stage == "Tracing.end" else 1)
    assert session.detach_calls == 1
    assert not session.listeners
    _assert_listener_cleanup_precedes_detach(session)
    before_emit = _bridge_states(page)
    session.emit("Tracing.tracingComplete", session.completion_event)
    session.emit("Tracing.bufferUsage", {"percentFull": 0.75})
    assert _bridge_states(page) == before_emit
    assert collector.finish() is result


def test_finish_before_start_is_rejected_without_starting_or_leaking() -> None:
    """Finish cannot silently manufacture an unavailable result before start."""
    session = _FakeCdp([])
    collector, _page = _collector(session)

    with pytest.raises(RuntimeError, match="start"):
        collector.finish()

    assert session.commands == []
    assert session.detach_calls == 0


@pytest.mark.parametrize(
    "event",
    [
        {"percentFull": float("nan"), "eventCount": 1, "value": 1},
        {"percentFull": float("inf"), "eventCount": 1, "value": 1},
        {"percentFull": True, "eventCount": 1, "value": 1},
        {"percentFull": -0.1, "eventCount": 1, "value": 1},
        {"percentFull": 1.1, "eventCount": 1, "value": 1},
        {"percentFull": 0.5, "eventCount": "1", "value": 1},
        {"percentFull": 0.5, "eventCount": -1, "value": 1},
        {"percentFull": 0.5, "eventCount": 2**63, "value": 1},
        {"percentFull": 0.5, "eventCount": 1, "value": float("nan")},
        {"percentFull": 0.5, "eventCount": 1, "value": True},
        {"percentFull": 0.5, "eventCount": 1, "value": -0.1},
        {"percentFull": 0.5, "eventCount": 1, "value": 1.1},
        {},
    ],
)
def test_invalid_buffer_usage_is_counted_without_entering_bridge_state(
    event: dict[str, object],
) -> None:
    """Invalid or unbounded usage scalars are counted and never exposed."""
    session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    collector, page = _collector(session)
    collector.start()

    session.emit("Tracing.bufferUsage", {**event, "unrelated": _Bomb()})
    state = next(iter(page.exposed.values()))()

    assert state["invalid_buffer_usage_event_count"] == 1
    assert state["buffer_usage_event_count"] == 0
    assert state["max_buffer_percent_full"] is None
    numeric_values = [
        value
        for value in state.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    assert all(math.isfinite(value) and abs(value) <= 2**53 for value in numeric_values)
    result = collector.finish()
    assert result.raw_json == _VALID_TRACE
    assert result.metadata.invalid_buffer_usage_event_count == 1


def test_arbitrarily_large_buffer_event_count_is_invalid_without_callback_error() -> (
    None
):
    """Unbounded Python integers are rejected without float conversion overflow."""
    session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    collector, page = _collector(session)
    collector.start()

    session.emit(
        "Tracing.bufferUsage",
        {"percentFull": 0.5, "eventCount": 2**100000, "value": 0.5},
    )
    state = next(iter(page.exposed.values()))()

    assert state["invalid_buffer_usage_event_count"] == 1
    assert state["buffer_usage_event_count"] == 0
    numeric_values = [
        value
        for value in state.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    assert all(math.isfinite(value) and abs(value) <= 2**53 for value in numeric_values)
    result = collector.finish()
    assert result.raw_json == _VALID_TRACE
    assert result.metadata.invalid_buffer_usage_event_count == 1


@pytest.mark.parametrize("field", ["percentFull", "value"])
def test_arbitrarily_large_buffer_fraction_is_invalid_without_callback_error(
    field: str,
) -> None:
    """Unbounded fraction integers are rejected without float conversion overflow."""
    session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    collector, page = _collector(session)
    collector.start()
    event: dict[str, object] = {
        "percentFull": 0.5,
        "eventCount": 1,
        "value": 0.5,
    }
    event[field] = 2**100000

    session.emit("Tracing.bufferUsage", event)
    state = next(iter(page.exposed.values()))()

    assert state["invalid_buffer_usage_event_count"] == 1
    assert state["buffer_usage_event_count"] == 0
    assert state["max_buffer_percent_full"] is None
    numeric_values = [
        value
        for value in state.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    assert all(math.isfinite(value) and abs(value) <= 2**53 for value in numeric_values)
    result = collector.finish()
    assert result.raw_json == _VALID_TRACE
    assert result.metadata.invalid_buffer_usage_event_count == 1


@pytest.mark.parametrize(
    ("payload", "base64_encoded", "failure_category"),
    [
        (b"\xff", True, "invalid_utf8"),
        (b"raw-secret-not-json", False, "invalid_json"),
        (b'{"traceEvents":[],"bad":NaN}', False, "invalid_json"),
        (b'{"traceEvents":[],"bad":Infinity}', False, "invalid_json"),
        (b"[]", False, "invalid_schema"),
        (b'{"traceEvents":{}}', False, "invalid_schema"),
    ],
)
def test_trace_payload_requires_utf8_json_object_and_trace_events_list(
    payload: bytes, base64_encoded: bool, failure_category: str
) -> None:
    """Only a UTF-8 JSON object containing a traceEvents list is available."""
    session = _FakeCdp([_chunk(payload, base64_encoded=base64_encoded, eof=True)])
    collector, _page = _collector(session)
    collector.start()

    result = collector.finish()

    assert result.raw_json is None
    assert result.metadata.failure_category == failure_category
    assert result.metadata.schema is None
    assert "raw-secret-not-json" not in (result.metadata.failure_message or "")
    assert "raw-secret-not-json" not in repr(result)


def test_result_and_metadata_are_immutable_and_hide_raw_bytes_from_repr() -> None:
    """Ephemeral bytes cannot be mutated or accidentally printed with the result."""
    module = _native_trace()
    config = module.NativeTraceConfig(
        max_decoded_bytes=65_536,
        max_chunks=7,
        deadline_seconds=3.5,
        native_buffer_size_kb=16,
    )
    session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    collector, _page = _collector(session, config=config)
    collector.start()
    result = collector.finish()

    assert _VALID_TRACE.decode() not in repr(result)
    with pytest.raises(FrozenInstanceError):
        result.raw_json = b"replacement"
    with pytest.raises(FrozenInstanceError):
        result.metadata.failure_category = "replacement"
    assert result.metadata.categories == _CATEGORIES
    assert result.metadata.read_chunk_size == 65_536
    assert result.metadata.max_decoded_bytes == 65_536
    assert result.metadata.max_chunks == 7
    assert result.metadata.deadline_seconds == 3.5
    assert result.metadata.native_buffer_size_kb == 16
    assert (
        result.metadata.native_buffer_size_kb * 1024 < result.metadata.max_decoded_bytes
    )
    assert result.metadata.chunks_read == 1
    assert result.metadata.decoded_bytes == len(_VALID_TRACE)
    assert result.metadata.sha256 == hashlib.sha256(_VALID_TRACE).hexdigest()


def test_lifecycle_is_start_once_finish_idempotent_and_cleans_once() -> None:
    """Repeated lifecycle calls neither restart tracing nor repeat cleanup."""
    session = _FakeCdp([_chunk(_VALID_TRACE, base64_encoded=False, eof=True)])
    collector, _page = _collector(session)
    collector.start()
    with pytest.raises(RuntimeError, match="start"):
        collector.start()

    first = collector.finish()
    second = collector.finish()

    assert second is first
    assert session.close_calls == 1
    assert session.detach_calls == 1
    assert [method for method, _params in session.commands].count("Tracing.end") == 1
    _assert_listener_cleanup_precedes_detach(session)
    assert not session.listeners
    cached_completion_count = first.metadata.completion_count
    session.emit(
        "Tracing.tracingComplete",
        {
            "stream": "late-stream",
            "dataLossOccurred": False,
        },
    )
    session.emit("Tracing.bufferUsage", {"percentFull": 0.9})
    assert collector.finish() is first
    assert first.metadata.completion_count == cached_completion_count


@pytest.mark.parametrize("primary_failure", [False, True])
def test_cleanup_failures_are_secondary_and_cleanup_is_attempted_once(
    primary_failure: bool,
) -> None:
    """Close and detach errors are recorded without overwriting a primary failure."""
    payload = b"not-json" if primary_failure else _VALID_TRACE
    session = _FakeCdp(
        [_chunk(payload, base64_encoded=False, eof=True)],
        close_error="close sentinel",
        detach_error="detach sentinel",
    )
    collector, _page = _collector(session)
    collector.start()

    result = collector.finish()

    assert result.metadata.cleanup_errors == (
        "IO.close:RuntimeError",
        "detach:RuntimeError",
    )
    assert session.close_calls == 1
    assert session.detach_calls == 1
    if primary_failure:
        assert result.raw_json is None
        assert result.metadata.failure_category == "invalid_json"
    else:
        assert result.raw_json == _VALID_TRACE
        assert result.metadata.failure_category is None


def test_public_surface_has_no_persistence_and_documents_the_memory_bound() -> None:
    """The helper stays ephemeral and names the public-send deadline limitation."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    assert spec.origin is not None
    source = Path(spec.origin).read_text(encoding="utf-8")
    tree = ast.parse(source)
    public_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and not node.name.startswith("_")
    }

    assert public_names >= {
        "NativeTraceCollector",
        "NativeTraceConfig",
        "read_trace_stream",
    }
    assert not public_names & {"save", "write", "persist", "log"}
    all_callable_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert not all_callable_names & {"save", "write", "persist", "log"}
    imported_roots = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not imported_roots & {
        "httpx",
        "logging",
        "os",
        "pathlib",
        "requests",
        "socket",
        "subprocess",
        "therapy",
    }
    imported_modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not any(
        module == "tests.suites" or module.startswith("tests.suites.")
        for module in imported_modules
    )
    forbidden_calls = {
        "open",
        "print",
        "write",
        "write_bytes",
        "write_text",
        "debug",
        "info",
        "warning",
        "error",
        "exception",
        "critical",
        "log",
    }
    actual_forbidden_calls = {
        call.func.id
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in forbidden_calls
    } | {
        call.func.attr
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr in forbidden_calls
    }
    assert not actual_forbidden_calls

    registered_callbacks: dict[str, str] = {}
    for call in ast.walk(tree):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "on"
            and len(call.args) >= 2
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            continue
        callback = call.args[1]
        if isinstance(callback, ast.Name):
            registered_callbacks[call.args[0].value] = callback.id
        elif isinstance(callback, ast.Attribute):
            registered_callbacks[call.args[0].value] = callback.attr
        else:
            raise AssertionError("CDP callbacks must be named for static review")
    assert registered_callbacks.keys() >= {
        "Tracing.tracingComplete",
        "Tracing.bufferUsage",
    }
    definitions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    callback_forbidden_calls = {
        "send",
        "detach",
        "evaluate",
        "wait_for_function",
        "read_trace_stream",
        "sha256",
        "open",
        "write",
        "write_bytes",
        "write_text",
        "dumps",
        "loads",
        "b64decode",
        "print",
    }
    for callback_name in registered_callbacks.values():
        callback = definitions[callback_name]
        called = {
            call.func.id
            for call in ast.walk(callback)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        } | {
            call.func.attr
            for call in ast.walk(callback)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        }
        assert not called & callback_forbidden_calls

    assert "64 MiB" in source
    assert "decoded payload" in source
    assert "total process memory" in source
    assert "stuck" in source
    assert "outer" in source
    assert "deadline" in source
    assert ".once(" not in source
    assert "time.sleep" not in source
    assert "._sync" not in source
    assert "._impl" not in source
    assert "._loop" not in source
    module_doc = (ast.get_docstring(tree) or "").lower()
    assert "ephemeral raw json" in module_doc
    assert "privacy projector" in module_doc
    assert "does not launch the sut" in module_doc
