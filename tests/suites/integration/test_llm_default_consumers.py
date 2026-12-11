import asyncio
import json
from typing import cast

import httpx
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from therapy import llm_defaults
from therapy.dialogue.reply_warmth import ollama_endpoint
from therapy.dialogue.responder import make_text_responder
from therapy.integrations.pipecat import observability, pipeline
from therapy.knowledge.context import TurnContext
from therapy.memory import summarizer


@pytest.mark.parametrize(
    ("consumer", "provider"),
    [
        (consumer, provider)
        for consumer in ("responder", "summarizer", "pipeline", "observability")
        for provider in ("anthropic", "openrouter", "ollama")
    ]
    + [("reply_warmth", "ollama")],
)
def test_consumer_follows_provider_defaults(
    consumer: str, provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "THERAPY_LLM_MODEL",
        "THERAPY_TEST_MODE",
        "OLLAMA_BASE_URL",
        "THERAPY_OLLAMA_REMOTE_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(summarizer, "capture_service", lambda: None)

    requests: list[httpx.Request] = []

    async def send(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        requests.append(request)
        if provider == "anthropic":
            return httpx.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "test",
                    "content": [{"type": "text", "text": "Reply."}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Reply."}}]}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)

    async def resolve() -> tuple[str, str | None]:
        if consumer == "reply_warmth":
            url, model = ollama_endpoint()
            return model, url
        if consumer == "pipeline":
            service: object = pipeline.make_llm_service()
            client = cast("AsyncAnthropic | AsyncOpenAI", vars(service)["_client"])
            try:
                model = cast(str, vars(service)["_settings"].model)
                url = str(client.base_url).removesuffix("/")
                return model, url if provider == "ollama" else None
            finally:
                await client.close()
        if consumer == "observability":
            telemetry = observability.build_task_telemetry(
                object(), session_id=None, pc_id="test"
            )
            observer = next(
                observer
                for observer in telemetry["observers"]
                if isinstance(observer, observability.InteractionCaptureObserver)
            )
            return cast(str, vars(observer)["_requested_model"]), None
        requests.clear()
        if consumer == "responder":
            reply = await make_text_responder().respond(
                "Hello.", cast("TurnContext", {}), history=[], language="en"
            )
        else:
            reply = await summarizer.complete("System.", "Hello.")
        assert reply == "Reply."
        (request,) = requests
        payload = cast("dict[str, str]", json.loads(request.content))
        url = str(request.url).removesuffix("/chat/completions")
        return payload["model"], url if provider == "ollama" else None

    model_name = f"{provider.upper()}_MODEL"
    default_model = cast(str, getattr(llm_defaults, model_name))
    checks_url = provider == "ollama" and consumer != "observability"
    default_url = llm_defaults.OLLAMA_BASE_URL if checks_url else None
    assert asyncio.run(resolve()) == (default_model, default_url)

    changed_model = f"{provider}-replacement"
    changed_url = "http://replacement.invalid:11434/v1"
    monkeypatch.setattr(llm_defaults, model_name, changed_model)
    monkeypatch.setattr(llm_defaults, "OLLAMA_BASE_URL", changed_url)
    expected = changed_model, changed_url if checks_url else None
    actual = asyncio.run(resolve())
    assert actual == expected, f"{consumer} ({provider}) resolved {actual!r}, expected {expected!r}"
