import asyncio
import json
from typing import Any, cast

import httpx
import pytest
from openai import AsyncOpenAI
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.ollama.llm import OLLamaLLMService

from tests.suites.unit.test_remote_ollama import delta
from therapy.integrations.pipecat import pipeline


@pytest.mark.parametrize("remote", [None, "", "http://remote.invalid:11435/v1"])
def test_factory_preserves_the_shipped_request_and_changes_only_routing(
    remote: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    async def receive(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        sent.append((str(request.url), json.loads(await request.aread())))
        return httpx.Response(
            200,
            content=delta("A complete reply.")
            + delta(finish="stop")
            + b"data: [DONE]\n\n",
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("THERAPY_LLM_MODEL", "therapy-smollm3-capped")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://local.invalid:11434/v1")
    monkeypatch.delenv("THERAPY_OLLAMA_REMOTE_BASE_URL", raising=False)
    local = pipeline.make_llm_service()
    assert isinstance(local, OLLamaLLMService)
    if remote is not None:
        monkeypatch.setenv("THERAPY_OLLAMA_REMOTE_BASE_URL", remote)
    routed = pipeline.make_llm_service()
    assert isinstance(routed, OLLamaLLMService)
    context = LLMContext(
        messages=[
            {"role": "system", "content": "Synthetic persona."},
            {"role": "user", "content": "Synthetic question."},
        ]
    )

    def params(service: OLLamaLLMService) -> dict[str, Any]:
        invocation = service.get_llm_adapter().get_llm_invocation_params(
            context,
            system_instruction=None,
            convert_developer_to_user=not service.supports_developer_role,
        )
        return cast("dict[str, Any]", service.build_chat_completion_params(invocation))  # pyright: ignore[reportUnknownMemberType]

    assert params(routed) == params(local)
    assert params(routed)["reasoning_effort"] == "none"

    async def run() -> None:
        for service in (local, routed):
            stream = await service.get_chat_completions(context)
            try:
                assert (
                    "".join(
                        [chunk.choices[0].delta.content or "" async for chunk in stream]
                    )
                    == "A complete reply."
                )
            finally:
                await stream.close()
                await cast("AsyncOpenAI", vars(service)["_client"]).close()

    asyncio.run(run())
    assert sent[0][1] == sent[1][1]
    assert sent[0][0] == "http://local.invalid:11434/v1/chat/completions"
    assert (
        sent[1][0] == (remote or "http://local.invalid:11434/v1") + "/chat/completions"
    )
