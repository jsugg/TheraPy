"""Forgetting a claim while preparing a translation must stop the next send."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from therapy import extensions
from therapy.knowledge.translation import StaleMemory, translate_statements
from therapy.knowledge.user_model import UserModel
from therapy.memory import summarizer


@pytest.mark.parametrize("provider", ["routed", "ollama", "anthropic"])
@pytest.mark.parametrize("forget_at", ["journal", "retry"])
def test_forgotten_statement_never_reaches_next_provider_request(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, provider: str, forget_at: str,
) -> None:
    model = UserModel(data_dir)
    statement = "I prefer morning meetings."
    node = model.upsert_node("goal", statement, session_id="old")
    assert node is not None
    sent: list[httpx.Request] = []
    handle = AsyncMock()

    class Journal:
        async def start_attempt(self, **kwargs: object) -> AsyncMock:
            if forget_at == "journal":
                assert model.delete_node(node)
            return handle

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if forget_at == "retry" and len(sent) == 1:
            assert model.delete_node(node)
            if provider == "anthropic":
                return httpx.Response(429, headers={"retry-after": "0"}, json={"error": "busy"})
            return httpx.Response(400, json={"error": "unsupported reasoning_effort"})
        pytest.fail("Sent a statement after it was forgotten")

    route = extensions.LLMRoute("ollama", "fixture", base_url="https://gateway.invalid/v1")
    policy = extensions.WorkerPolicy(resolve_llm=lambda _owner, _purpose: route)
    monkeypatch.setattr(extensions, "_worker_policies", (policy,) if provider == "routed" else ())
    monkeypatch.setattr(summarizer, "capture_service", Journal)
    monkeypatch.setattr(summarizer, "llm_key", Mock(return_value="fixture"))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setenv("THERAPY_TEST_MODE", "0")
    monkeypatch.setenv("THERAPY_LLM", provider)

    with pytest.raises(StaleMemory):
        asyncio.run(translate_statements(model, "pt", [("node", node, statement)]))
    assert len(sent) == (1 if forget_at == "retry" else 0)
    handle.abandon.assert_awaited_once_with("cancelled")
    handle.fail.assert_not_awaited()
    handle.succeed.assert_not_awaited()
