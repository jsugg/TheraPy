"""Pinned provider SDKs carry tone notes only in the model request."""

import asyncio
import json
import logging

import httpx
import pytest
from anthropic import AsyncAnthropic
from loguru import logger
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.frames.frames import ErrorFrame, Frame, LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.ollama.llm import OLLamaLLMService

from therapy.integrations.pipecat import observability
from therapy.integrations.pipecat.dialogue_context import DialogueContext
from therapy.integrations.pipecat.observability import build_task_telemetry


def _stream(family: str) -> str:
    if family == "anthropic":
        delta = {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "A reply"},
        }
        return f"event: content_block_delta\ndata: {json.dumps(delta)}\n\n"
    chunk = {
        "id": "reply",
        "model": "synthetic-model",
        "object": "chat.completion.chunk",
        "created": 1,
        "choices": [{"index": 0, "delta": {"content": "A reply"}, "finish_reason": "stop"}],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


@pytest.mark.parametrize("family", ["anthropic", "ollama"])
def test_real_provider_keeps_notes_out_of_logs_errors_and_spans(
    family: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    # Exercise provider logs even if an earlier test initialized the quiet runtime.
    core = vars(logger)["_core"]
    monkeypatch.setattr(core, "activation_list", core.activation_list.copy())
    monkeypatch.setattr(core, "enabled", core.enabled.copy())
    logger.enable("pipecat")
    caplog.set_level(logging.DEBUG)
    marker = "PRIVATE_TONE_ERROR_37"
    provider = TracerProvider()
    spans = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    frames: list[Frame] = []
    logs: list[str] = []
    requests: list[str] = []
    service = (
        AnthropicLLMService(api_key="synthetic-key", settings=AnthropicLLMService.Settings(model="synthetic-model"))
        if family == "anthropic"
        else OLLamaLLMService(settings=OLLamaLLMService.Settings(model="synthetic-model"))
    )
    build_task_telemetry(service, session_id="synthetic-session", pc_id="synthetic")
    monkeypatch.setattr(service, "_tracing_enabled", True)
    private = DialogueContext(LLMContext(messages=[]))
    private.install_words(1, "user", "Synthetic words")
    assert private.note_before(1, {"role": "system", "content": marker})
    ordinary = LLMContext(messages=[{"role": "user", "content": "Ordinary words"}])

    async def push(frame: Frame, *_args: object) -> None:
        frames.append(frame)

    async def respond(request: httpx.Request) -> httpx.Response:
        content = (await request.aread()).decode()
        requests.append(content)
        if len(requests) == 1 or len(requests) == 4:
            return httpx.Response(200, text=_stream(family), headers={"content-type": "text/event-stream"})
        reflected = marker if marker in content else "ordinary rejection"
        return httpx.Response(
            400, json={"type": "error", "error": {"type": "invalid_request_error", "message": reflected}}
        )

    monkeypatch.setattr(service, "push_frame", push)

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as http:
            client: object = vars(service)["_client"]
            monkeypatch.setattr(client, "_client", http)
            for context in (private, private, ordinary, ordinary):
                await service.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)

    sink = logger.add(lambda message: logs.append(str(message)), level="DEBUG")
    try:
        asyncio.run(run())
        assert len(requests) == 4
        assert all(marker in request for request in requests[:2])
        assert all(marker not in request for request in requests[2:])
        assert [frame.text for frame in frames if isinstance(frame, LLMTextFrame)] == ["A reply", "A reply"]
        private_error, ordinary_error = [frame for frame in frames if isinstance(frame, ErrorFrame)]
        assert private_error.error == "LLM provider returned HTTP 400"
        assert private_error.exception is None
        assert ordinary_error.error == "LLM provider returned HTTP 400"
        assert ordinary_error.exception is None
        assert marker not in "".join(logs) + caplog.text
        assert "ordinary rejection" not in "".join(logs)
        finished = spans.get_finished_spans()
        assert finished
        assert all(marker not in span.to_json() for span in finished)
    finally:
        logger.remove(sink)
        provider.shutdown()


def test_real_provider_sends_tone_note_only_to_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(sink))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    note = "Voice-tone estimate PRIVATE_TONE_MARKER voice may sound sad."
    private = DialogueContext(LLMContext(messages=[]))
    private.install_words(1, "user", "Synthetic words")
    assert private.note_before(1, {"role": "system", "content": note})
    plain = DialogueContext(LLMContext(messages=[]))
    plain.install_words(2, "user", "Ordinary request")
    requests: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append((await request.aread()).decode())
        return httpx.Response(
            200,
            text=_stream("anthropic"),
            headers={"content-type": "text/event-stream"},
        )

    async def push(_frame: Frame, *_args: object) -> None:
        pass

    async def run() -> None:
        http = httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False)
        async with AsyncAnthropic(api_key="synthetic-key", http_client=http) as client:
            service = AnthropicLLMService(
                api_key="synthetic-key",
                settings=AnthropicLLMService.Settings(model="synthetic-model"),
                client=client,
            )
            build_task_telemetry(service, session_id="synthetic-session", pc_id="synthetic")
            monkeypatch.setattr(service, "_tracing_enabled", True)
            monkeypatch.setattr(service, "push_frame", push)
            frame = LLMContextFrame(context=private)
            with provider.get_tracer("therapy.interactions").start_as_current_span("private request"):
                await service.process_frame(frame, FrameDirection.DOWNSTREAM)
            assert note in requests[0]
            spans = sink.get_finished_spans()
            assert spans
            assert all(note not in span.to_json() for span in spans)
            assert all(
                getattr(span.instrumentation_scope, "name", None) != "pipecat"
                for span in spans
            )
            captured = observability._context_messages(frame)  # pyright: ignore[reportPrivateUsage]
            assert note not in json.dumps(captured)
            assert "Synthetic words" in json.dumps(captured)

            sink.clear()
            await service.process_frame(LLMContextFrame(context=plain), FrameDirection.DOWNSTREAM)
            assert any(
                getattr(span.instrumentation_scope, "name", None) == "pipecat"
                for span in sink.get_finished_spans()
            )

    try:
        asyncio.run(run())
    finally:
        provider.shutdown()
