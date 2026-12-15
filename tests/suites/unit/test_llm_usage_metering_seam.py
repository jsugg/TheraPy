import asyncio
import threading

import httpx
import pytest
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from therapy import extensions
from therapy.dialogue import llm_transport
from therapy.extensions import Extension, LLMRoute, LLMUsageReport, WorkerPolicy
from therapy.inference_routing import report_llm_usage
from therapy.integrations.pipecat.observability import (
    MetricsFrameAdapter,
    build_task_telemetry,
)


def _mock_completion(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response,
) -> list[LLMUsageReport]:
    def respond(_request: httpx.Request) -> httpx.Response:
        return response

    def new_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(respond))

    reports: list[LLMUsageReport] = []
    monkeypatch.setattr(llm_transport, "_new_client", new_client)
    monkeypatch.setattr(extensions, "_extensions", (Extension(record_llm_usage=reports.append),))
    monkeypatch.setattr(extensions, "_worker_policies", ())
    monkeypatch.delenv("THERAPY_LLM_CREDENTIAL_REF", raising=False)
    return reports


def test_anthropic_http_reports_both_cache_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"usage": {
        "input_tokens": 9, "output_tokens": 12,
        "cache_creation_input_tokens": 40, "cache_read_input_tokens": 82,
    }}
    reports = _mock_completion(monkeypatch, httpx.Response(200, json=body))
    route = LLMRoute("anthropic", "claude", credential_ref="managed", route_id="chat-1")

    with llm_transport.llm_request_scope("acct", "chat"):
        response = asyncio.run(llm_transport.post_completion(
            "https://anthropic.example/v1/messages", {"model": "revision"}, None, route=route,
        ))

    assert response.json() == body
    # Mutation: replace cache_creation_tokens with 0 in the HTTP report.
    assert reports == [LLMUsageReport(
        "acct", "chat", "anthropic", "claude", credential_ref="managed", route_id="chat-1",
        input_tokens=9, output_tokens=12, cache_creation_tokens=40, cache_read_tokens=82,
    )]


@pytest.mark.parametrize("cost", [0.00123, 0])
def test_openrouter_http_reports_cost_and_cached_tokens(
    monkeypatch: pytest.MonkeyPatch, cost: float,
) -> None:
    reports = _mock_completion(monkeypatch, httpx.Response(200, json={"usage": {
        "prompt_tokens": 26, "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 11}, "cost": cost,
    }}))
    monkeypatch.setenv("THERAPY_LLM_CREDENTIAL_REF", "server-key")

    asyncio.run(llm_transport.post_completion(
        "https://openrouter.ai/api/v1/chat/completions", {"model": "vendor/model"}, None, route=None,
    ))

    assert reports == [LLMUsageReport(
        "default", "background", "openrouter", "vendor/model", credential_ref="server-key",
        input_tokens=26, output_tokens=7, cache_read_tokens=11, reported_cost_usd=cost,
    )]


def test_ollama_http_reports_native_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    reports = _mock_completion(monkeypatch, httpx.Response(200, json={
        "prompt_eval_count": 17, "eval_count": 5,
    }))

    asyncio.run(llm_transport.post_completion(
        "http://localhost:11434/api/chat", {"model": "local"}, None, route=None,
    ))

    assert reports == [LLMUsageReport(
        "default", "background", "ollama", "local", input_tokens=17, output_tokens=5,
    )]


@pytest.mark.parametrize("content", [
    b"not json", b"[]", b'{"choices": []}',
    b'{"usage": {"prompt_tokens": 0, "completion_tokens": 0}}',
    b'{"usage": {"prompt_tokens": true, "completion_tokens": "1", "cost": "unknown"}}',
])
def test_http_ignores_absent_or_empty_usage(
    monkeypatch: pytest.MonkeyPatch, content: bytes,
) -> None:
    reports = _mock_completion(monkeypatch, httpx.Response(200, content=content))

    response = asyncio.run(llm_transport.post_completion(
        "https://api.openai.com/v1/chat/completions", {"model": "model"}, None, route=None,
    ))

    assert response.content == content
    assert reports == []


def test_failed_recorder_does_not_stop_dispatch_or_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"usage": {"prompt_tokens": 7}}
    reports = _mock_completion(monkeypatch, httpx.Response(200, json=body))

    def fail(report: LLMUsageReport) -> None:
        reports.append(report)
        raise RuntimeError("recorder unavailable")

    worker_reports: list[LLMUsageReport] = []
    monkeypatch.setattr(extensions, "_extensions", (Extension(record_llm_usage=fail),))
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(record_llm_usage=worker_reports.append),))
    report = LLMUsageReport("default", "background", "openai_compatible", "model", input_tokens=7)

    # Mutation: let a failing hook's RuntimeError escape report_llm_usage.
    report_llm_usage(report)
    response = asyncio.run(llm_transport.post_completion(
        "https://api.openai.com/v1/chat/completions", {"model": "model"}, None, route=None,
    ))

    assert response.json() == body
    assert reports == worker_reports == [report, report]


def test_zero_cost_and_cache_only_reports_are_dispatched(monkeypatch: pytest.MonkeyPatch) -> None:
    reports: list[LLMUsageReport] = []
    monkeypatch.setattr(extensions, "_extensions", (Extension(record_llm_usage=reports.append),))
    monkeypatch.setattr(extensions, "_worker_policies", ())

    report_llm_usage(LLMUsageReport("acct", "chat", "openrouter", "model"))
    cost_only = LLMUsageReport("acct", "chat", "openrouter", "model", reported_cost_usd=0.0)
    cache_only = LLMUsageReport("acct", "chat", "anthropic", "model", cache_read_tokens=41)
    report_llm_usage(cost_only)
    report_llm_usage(cache_only)

    assert reports == [cost_only, cache_only]


def test_pipecat_reports_usage_once_without_waiting_for_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    reports: list[tuple[LLMUsageReport, int, bool]] = []

    async def scenario() -> int:
        llm = FrameProcessor(name="AnthropicLLMService")
        downstream = FrameProcessor()
        frame = MetricsFrame([LLMUsageMetricsData(
            processor=llm.name, model="provider-model", value=LLMTokenUsage(
                prompt_tokens=13, completion_tokens=8, total_tokens=21,
                cache_read_input_tokens=24, cache_creation_input_tokens=30,
            ),
        )])
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        release = threading.Event()
        finished = asyncio.Event()

        def record(report: LLMUsageReport) -> None:
            released = release.wait(timeout=3)
            reports.append((report, threading.get_ident(), released))
            loop.call_soon_threadsafe(finished.set)

        monkeypatch.setattr(extensions, "_extensions", ())
        monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(record_llm_usage=record),))
        telemetry = build_task_telemetry(
            llm, session_id=None, pc_id="peer", account_id="voice-account", provider="anthropic",
            model="route-model", credential_ref="voice-key", route_id="voice-route",
        )
        adapter = next(observer for observer in telemetry["observers"] if isinstance(observer, MetricsFrameAdapter))
        for source in (llm, downstream):
            await adapter.on_push_frame(FramePushed(
                source=source, destination=downstream, frame=frame,
                direction=FrameDirection.DOWNSTREAM, timestamp=0,
            ))
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=3)
        return loop_thread

    loop_thread = asyncio.run(scenario())
    ((report, hook_thread, released),) = reports
    assert hook_thread != loop_thread
    assert released
    assert report == LLMUsageReport(
        "voice-account", "chat", "anthropic", "route-model", credential_ref="voice-key",
        route_id="voice-route", input_tokens=13, output_tokens=8,
        cache_creation_tokens=30, cache_read_tokens=24,
    )
