"""End-to-end LLM boundary capture through `complete()`.

A local fake OpenAI-style provider serves `/chat/completions`; the journal
must hold the exact pre-dispatch request, ordered native evidence, and the
terminal — for success, HTTP error, and transport failure — plus the
capture-unavailable policy per mode.
"""

import asyncio
import io
import json
import threading
from collections.abc import Coroutine, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.utils.type_contracts import FreePort, MetricCall, metric_recorder
from therapy.dialogue.policy_completion import ProviderRequestFailed
from therapy.memory.summarizer import complete
from therapy.observability.capture import (
    CaptureService,
    CaptureUnavailable,
    set_capture_service,
    start_capture,
)
from therapy.observability.config import ObservabilityConfig
from therapy.observability.context import TraceContext, trace_scope
from therapy.observability.interactions import (
    InteractionError,
    InteractionRequest,
    InteractionResponse,
    require_json_object,
)
from therapy.observability.journal import JournalStore, LoadedInteraction
from therapy.observability.model import CaptureMode, InteractionOperation, Provider

COMPLETION_TEXT = "A captured synthetic completion."


@pytest.mark.parametrize("outcome", ["success", "error", "incomplete"])
def test_attempt_events_keep_client_uuid_and_record_trace_separate_from_turn_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    outcome: str,
) -> None:
    from therapy.observability import capture

    client_turn_id = "37a669fe-75ef-4983-8f96-304a5163875b"
    recorded = TraceContext("a" * 32, "b" * 16)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setattr(capture, "current_trace_context", lambda: recorded)

    async def scenario() -> None:
        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        try:
            with trace_scope(TraceContext("c" * 32, "d" * 16)):
                handle = await runtime.service.start_attempt(
                    operation=InteractionOperation.REPLY,
                    provider=Provider.OLLAMA,
                    requested_model="m",
                    request=InteractionRequest(system_instructions="", messages=()),
                    provider_request={},
                    turn_id=17,
                    client_turn_id=client_turn_id,
                )
            assert handle.record.turn_id == 17
            assert handle.client_turn_id == client_turn_id
            assert handle.record.to_json_dict()["turn_id"] == 17
            with trace_scope(TraceContext("e" * 32, "f" * 16)):
                if outcome == "success":
                    await handle.succeed(InteractionResponse(), {})
                elif outcome == "error":
                    await handle.fail(
                        InteractionError(None, "TestError", None, None, 0, None)
                    )
                else:
                    await handle.incomplete("barge_in")
        finally:
            await runtime.close()

    asyncio.run(scenario())
    events = [
        require_json_object(json.loads(line), "test.log.event")
        for line in broad_log.getvalue().splitlines()
    ]
    attempts = [event for event in events if event.get("component") == "llm"]
    assert [event["event.name"] for event in attempts] == [
        "llm.attempt_started",
        "llm.attempt",
    ]
    assert attempts[-1]["outcome"] == outcome
    for event in attempts:
        assert event["turn_id"] == client_turn_id
        assert event["trace_id"] == recorded.trace_id
        assert event["span_id"] == recorded.span_id


class _FakeProvider(BaseHTTPRequestHandler):
    behavior = "ok"  # ok | rate_limit | error_body | anthropic_retry
    attempts = 0

    def do_POST(self) -> None:
        type(self).attempts += 1
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.behavior == "anthropic_retry" and self.attempts == 1:
            body = json.dumps(
                {
                    "type": "error",
                    "error": {
                        "type": "rate_limit_error",
                        "message": "private-rate-limit-canary",
                    },
                }
            )
            self.send_response(429)
        elif self.behavior == "anthropic_retry":
            body = json.dumps(
                {
                    "id": "msg-fake-1",
                    "type": "message",
                    "role": "assistant",
                    "model": "fake-model",
                    "content": [{"type": "text", "text": COMPLETION_TEXT}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 8},
                }
            )
            self.send_response(200)
        elif self.behavior == "rate_limit":
            body = json.dumps({"error": {"message": "slow down", "code": 429}})
            self.send_response(429)
        elif self.behavior == "error_body":
            body = json.dumps({"error": {"message": "exact provider error body"}})
            self.send_response(500)
        else:
            body = json.dumps(
                {
                    "id": "chatcmpl-fake-1",
                    "model": "fake-model",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": COMPLETION_TEXT,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                }
            )
            self.send_response(200)
        payload = body.encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("request-id", f"request-fake-{self.attempts}")
        self.send_header("retry-after", "0")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def provider() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeProvider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _FakeProvider.behavior = "ok"
    _FakeProvider.attempts = 0
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    thread.join(timeout=5)


def _run[T](coro: Coroutine[object, object, T]) -> T:
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _loaded(store: JournalStore, interaction_id: str) -> LoadedInteraction:
    """Load one required journal row for assertions."""
    loaded = store.load(interaction_id)
    assert loaded is not None
    return loaded


def test_capture_requires_running_loop_setup(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Success path: pre-dispatch request, native event, and terminal are
    exactly journaled; the return value is unchanged."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    from therapy.observability import telemetry

    metric_calls: list[MetricCall] = []
    monkeypatch.setattr(
        telemetry,
        "record_metric",
        metric_recorder(metric_calls),
    )
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        try:
            result = await complete(
                "system prompt with exact content",
                "user words with exact content",
                provider="ollama",
                base_url=provider,
                model="fake-model",
                operation=InteractionOperation.SUMMARY,
                session_id="sess-capture-1",
            )
            assert result == COMPLETION_TEXT
            assert runtime.writer is not None
            await runtime.writer.flush()

            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1
            loaded = _loaded(store, ids[0])
            row = loaded["interaction"]
            assert row["status"] == "succeeded"
            assert row["operation"] == "summary"
            assert row["provider"] == "ollama"
            canonical_request_json = row["canonical_request_json"]
            assert canonical_request_json is not None
            request = json.loads(canonical_request_json)
            assert request["system_instructions"] == "system prompt with exact content"
            assert request["messages"][0]["content"] == "user words with exact content"
            native_request = json.loads(row["provider_request_json"])
            assert native_request["model"] == "fake-model"
            assert native_request["stream"] is False
            terminal_json = row["terminal_json"]
            assert terminal_json is not None
            terminal = json.loads(terminal_json)
            assert terminal["kind"] == "success"
            assert terminal["response"]["completion"] == COMPLETION_TEXT
            kinds = [event["kind"] for event in loaded["events"]]
            assert kinds == ["provider_event"]
            assert store.verify_checksums(ids[0])
        finally:
            await runtime.close()

    _run(scenario())
    assert (
        "therapy_outbound_requests_total",
        1,
        {
            "destination": "ollama",
            "operation": "post",
            "status_class": "2xx",
            "tls": "false",
            "outcome": "success",
        },
    ) in metric_calls
    assert {
        attrs["direction"]
        for name, _, attrs in metric_calls
        if name == "therapy_outbound_bytes"
    } == {"request", "response"}
    assert "exact content" not in repr(metric_calls)


@pytest.mark.parametrize(
    ("behavior", "expected_status", "expected_type"),
    [("rate_limit", 429, "http_error"), ("error_body", 500, "http_error")],
)
def test_upstream_error_body_is_excluded_from_capture(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
    expected_status: int,
    expected_type: str,
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()
    _FakeProvider.behavior = behavior

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        try:
            with pytest.raises(RuntimeError) as failure:
                await complete(
                    "sys",
                    "user",
                    provider="ollama",
                    base_url=provider,
                    model="fake-model",
                    operation=InteractionOperation.DISTILL,
                )
            assert runtime.writer is not None
            await runtime.writer.flush()
            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1
            row = _loaded(store, ids[0])["interaction"]
            assert row["status"] == "failed"
            terminal_json = row["terminal_json"]
            assert terminal_json is not None
            terminal = json.loads(terminal_json)
            assert terminal["kind"] == "error"
            assert terminal["error"]["http_status"] == expected_status
            assert terminal["error"]["provider_type"] == expected_type
            assert terminal["error"].get("provider_error_body") is None
            assert failure.value.__context__ is None
        finally:
            await runtime.close()

    _run(scenario())


def test_anthropic_rate_limit_retry_is_captured_before_success(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.observability import telemetry

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", provider.removesuffix("/v1"))
    _FakeProvider.behavior = "anthropic_retry"
    metric_calls: list[MetricCall] = []
    monkeypatch.setattr(
        telemetry,
        "record_metric",
        metric_recorder(metric_calls),
    )
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        try:
            result = await complete(
                "private-retry-system-canary",
                "private-retry-user-canary",
                provider="anthropic",
                model="fake-model",
                operation=InteractionOperation.SUMMARY,
            )
            assert result == COMPLETION_TEXT
            assert runtime.writer is not None
            await runtime.writer.flush()

            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1
            loaded = _loaded(store, ids[0])
            terminal_json = loaded["interaction"]["terminal_json"]
            assert terminal_json is not None
            terminal = json.loads(terminal_json)
            assert terminal["kind"] == "success"
            assert terminal["provider_terminal"]["sdk_retries_taken"] == 1
            assert terminal["provider_terminal"]["request_id"] == "request-fake-2"
            events = loaded["events"]
            assert [event["kind"] for event in events] == ["retry", "provider_event"]
            retry = json.loads(events[0]["payload_json"])
            assert retry["retry_attempt"] == 0
            assert retry["http_status"] == 429
            assert "private-rate-limit-canary" not in json.dumps(retry)
            assert retry.get("provider_error_body") is None
        finally:
            await runtime.close()

    _run(scenario())

    assert _FakeProvider.attempts == 2
    assert (
        "therapy_llm_requests_total",
        1,
        {"provider": "anthropic", "operation": "summary", "outcome": "success"},
    ) in metric_calls
    assert (
        "therapy_outbound_retry_count",
        1,
        {"destination": "anthropic"},
    ) in metric_calls
    assert "private-retry" not in repr(metric_calls).casefold()


def test_transport_failure_is_terminal_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free_port: FreePort
) -> None:
    from therapy.observability import telemetry

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()
    dead_endpoint = f"http://127.0.0.1:{free_port()}/v1"
    metric_calls: list[MetricCall] = []
    monkeypatch.setattr(
        telemetry,
        "record_metric",
        metric_recorder(metric_calls),
    )

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        try:
            with pytest.raises(ProviderRequestFailed) as failure:
                await complete(
                    "sys",
                    "user",
                    provider="ollama",
                    base_url=dead_endpoint,
                    model="fake-model",
                    operation=InteractionOperation.RECAP,
                )
            assert failure.value.__context__ is None
            assert runtime.writer is not None
            await runtime.writer.flush()
            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            row = _loaded(store, ids[0])["interaction"]
            assert row["status"] == "failed"
            terminal_json = row["terminal_json"]
            assert terminal_json is not None
            terminal = json.loads(terminal_json)
            assert terminal["error"]["http_status"] is None
            assert terminal["error"]["provider_type"] == "ConnectError"
        finally:
            await runtime.close()

    _run(scenario())
    assert (
        "therapy_outbound_requests_total",
        1,
        {
            "destination": "ollama",
            "operation": "post",
            "status_class": "none",
            "tls": "false",
            "outcome": "error",
        },
    ) in metric_calls
    assert dead_endpoint not in repr(metric_calls)


@dataclass(frozen=True)
class _HangingEndpoint:
    base_url: str
    arrived: threading.Event


@pytest.fixture
def hanging_provider() -> Iterator[_HangingEndpoint]:
    """A provider that takes the request and never answers until teardown."""
    arrived = threading.Event()
    release = threading.Event()

    class _Hang(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            arrived.set()
            release.wait()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Hang)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _HangingEndpoint(f"http://127.0.0.1:{server.server_port}/v1", arrived)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


_OBSERVED_WITHIN_S = 30.0


def _hanging_capture_env(
    endpoint: _HangingEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ObservabilityConfig:
    """Route both provider branches at `endpoint` and journal under `tmp_path`."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint.base_url.removesuffix("/v1"))
    return ObservabilityConfig.from_env()


async def _in_flight_completion(
    endpoint: _HangingEndpoint, provider_name: str
) -> asyncio.Future[str]:
    """A summary completion that the provider is holding open, not yet answered."""
    call = asyncio.ensure_future(
        complete(
            "sys",
            "user",
            provider=provider_name,
            base_url=endpoint.base_url,
            model="fake-model",
            operation=InteractionOperation.SUMMARY,
        )
    )
    reached = await asyncio.to_thread(endpoint.arrived.wait, _OBSERVED_WITHIN_S)
    assert reached, "the provider never received the completion request"
    return call


def _assert_attempt_closed_as_cancelled(
    store: JournalStore | None, broad_log: io.StringIO
) -> None:
    """One journal row terminal `incomplete`, and its broad twin says the same."""
    assert store is not None
    ids = list(store.iter_interaction_ids())
    assert len(ids) == 1
    row = _loaded(store, ids[0])["interaction"]
    assert row["status"] == "incomplete", "the cancelled attempt was left open"
    terminal_json = row["terminal_json"]
    assert terminal_json is not None
    assert json.loads(terminal_json) == {"kind": "incomplete", "reason": "cancelled"}
    events = [
        require_json_object(json.loads(line), "test.log.event")
        for line in broad_log.getvalue().splitlines()
    ]
    attempts = [
        (event["event.name"], event["operation"], event["outcome"])
        for event in events
        if event.get("component") == "llm"
    ]
    assert attempts == [
        ("llm.attempt_started", "summary", "started"),
        ("llm.attempt", "summary", "incomplete"),
    ]


@pytest.mark.parametrize("provider_name", ["ollama", "anthropic"])
def test_a_cancelled_completion_is_closed_as_incomplete(
    hanging_provider: _HangingEndpoint,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    provider_name: str,
) -> None:
    """Housekeeping given up part-way still ends its attempt on both planes.

    The finalizer cancels an in-flight summary when the owner starts waiting.
    An attempt with no terminal reads as a model call in flight forever.
    """
    config = _hanging_capture_env(hanging_provider, tmp_path, monkeypatch)

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        try:
            call = await _in_flight_completion(hanging_provider, provider_name)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            assert runtime.writer is not None
            await runtime.writer.flush()
            _assert_attempt_closed_as_cancelled(runtime.store, broad_log)
        finally:
            await runtime.close()

    _run(scenario())


def test_a_second_cancel_does_not_interrupt_closing_the_attempt(
    hanging_provider: _HangingEndpoint,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
) -> None:
    """A cancel landing while the attempt is being closed must not abort the close."""
    config = _hanging_capture_env(hanging_provider, tmp_path, monkeypatch)

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        try:
            writer = runtime.writer
            assert writer is not None
            closing = asyncio.Event()
            proceed = asyncio.Event()
            closed = asyncio.Event()
            mark_incomplete = writer.mark_incomplete

            async def gated_mark_incomplete(interaction_id: str, reason: str) -> None:
                closing.set()
                await proceed.wait()
                await mark_incomplete(interaction_id, reason)
                closed.set()

            monkeypatch.setattr(writer, "mark_incomplete", gated_mark_incomplete)
            call = await _in_flight_completion(hanging_provider, "ollama")
            call.cancel()
            async with asyncio.timeout(_OBSERVED_WITHIN_S):
                await closing.wait()
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            proceed.set()
            async with asyncio.timeout(_OBSERVED_WITHIN_S):
                await closed.wait()
            await writer.flush()
            _assert_attempt_closed_as_cancelled(runtime.store, broad_log)
        finally:
            await runtime.close()

    _run(scenario())


def test_evaluation_mode_fails_closed_without_journal() -> None:
    service = CaptureService(None, mode=CaptureMode.EVALUATION)

    async def scenario() -> None:
        from therapy.observability.interactions import InteractionRequest, Message
        from therapy.observability.model import Provider

        with pytest.raises(CaptureUnavailable):
            await service.start_attempt(
                operation=InteractionOperation.EVALUATION,
                provider=Provider.OLLAMA,
                requested_model="m",
                request=InteractionRequest(
                    system_instructions="s", messages=(Message("user", "u"),)
                ),
                provider_request={"model": "m"},
            )

    _run(scenario())


def test_runtime_mode_without_journal_is_visible_gap_not_crash(
    provider: str,
) -> None:
    """Documented availability exception: journal missing at startup."""
    service = CaptureService(None, mode=CaptureMode.RUNTIME)
    set_capture_service(service)
    try:
        result = _run(
            complete(
                "sys",
                "user",
                provider="ollama",
                base_url=provider,
                model="fake-model",
                operation=InteractionOperation.SUMMARY,
            )
        )
        assert result == COMPLETION_TEXT
    finally:
        set_capture_service(None)


@pytest.mark.parametrize("adapter", ["ollama", "anthropic"])
def test_journal_failure_does_not_chain_the_upstream_response(
    adapter: str, provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.observability.capture import AttemptHandle

    class JournalUnavailable(RuntimeError):
        pass

    async def broken_journal(_handle: AttemptHandle, *_args: object, **_kwargs: object) -> None:
        raise JournalUnavailable("Journal unavailable")

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")
    monkeypatch.setattr(AttemptHandle, "fail", broken_journal)
    _FakeProvider.behavior = "error_body"

    async def scenario() -> None:
        runtime = await start_capture(ObservabilityConfig.from_env(), build_version="test")
        try:
            with pytest.raises(JournalUnavailable) as failure:
                await complete(
                    "Summarize.", "Synthetic conversation.", provider=adapter, model="fixture",
                    base_url=provider.removesuffix("/v1") if adapter == "anthropic" else provider,
                )
            assert failure.value.__context__ is None
        finally:
            await runtime.close()

    _run(scenario())
