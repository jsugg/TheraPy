# pyright: reportPrivateUsage=false
"""Inspect provider requests after editing a profile in an active voice session."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pipecat.processors.frame_processor import FrameProcessor

from tests.suites.integration import test_voice_turn_pipeline as voice
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore


@pytest.mark.parametrize("provider", ["openai_compatible", "openrouter"])
def test_voice_profile_edit_keeps_cached_persona(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    requests: list[dict[str, Any]] = []
    make_service = pipeline.make_llm_service

    def make_chat_service() -> FrameProcessor:
        # Keep the test audio pipeline, but send the detached context through the real chat service.
        monkeypatch.setenv("THERAPY_TEST_MODE", "0")
        return make_service()

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        event = {
            "id": "chat", "model": body["model"],
            "choices": [{"index": 0, "delta": {"content": "I'm listening."}, "finish_reason": "stop"}],
        }
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("THERAPY_LLM_MODEL", "anthropic/claude-opus-5-5" if provider == "openrouter" else "gpt-4o-mini")
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "standard")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)
    monkeypatch.setattr(pipeline, "make_llm_service", make_chat_service)

    async def deliver(handler: voice._AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "voice_replies", "enabled": False}, "test-client")
        for count, name in enumerate(("Marcela", "Beatriz"), 1):
            await asyncio.to_thread(store.set_profile, name=name)
            await handler(transport, {"type": "user_text", "text": f"Question {count}."}, "test-client")
            assert len(await voice._await_assistant_turns(session, count)) == count

    voice._run_bot_with_delivery(monkeypatch, deliver, new_session=False, resume_session_id=session)
    assert len(requests) == 2
    for body, name in zip(requests, ("Marcela", "Beatriz"), strict=True):
        messages = body["messages"]
        assert messages[-1]["role"] == "user"
        system = messages[0]["content"]
        if provider == "openrouter":
            assert system[0] == requests[0]["messages"][0]["content"][0]
            assert system[0]["cache_control"] == {"type": "ephemeral"}
            assert name not in system[0]["text"]
            assert name in system[1]["text"]
            assert json.dumps(body).count("cache_control") == 1
        else:
            assert system == requests[0]["messages"][0]["content"]
            assert body["prompt_cache_key"] == requests[0]["prompt_cache_key"]
            assert name not in system
            assert name in messages[-2]["content"]
    assert "Marcela" not in json.dumps(requests[1])
