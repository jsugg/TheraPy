"""Direct completion for an admitted endpoint with metadata-only capture."""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import lru_cache

import httpx

from therapy.dialogue.dispatch import (
    ProviderNotAdmitted,
    active_admitted_provider,
    active_reply_dispatch,
    admit_provider,
)
from therapy.extensions import ProviderIdentity
from therapy.observability.capture_policy import (
    active_metadata_capture,
    metadata_attempt,
)
from therapy.observability.telemetry import outbound_tls_context


@lru_cache(maxsize=1)
def _default_anthropic_base_url() -> str:
    from anthropic import Anthropic, DefaultHttpxClient

    with Anthropic(
        api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        http_client=DefaultHttpxClient(verify=outbound_tls_context()),
    ) as client:
        return str(client.base_url)


def anthropic_messages_endpoint(base_url: str | None = None) -> str:
    root = base_url or os.getenv("ANTHROPIC_BASE_URL") or _default_anthropic_base_url()
    return root.rstrip("/") + "/v1/messages"


def check_completion_policy(endpoint: str | None) -> None:
    dispatch = active_reply_dispatch.get()
    if active_metadata_capture.get() is not None and (
        dispatch is None or not dispatch.override.capture_policy.metadata_only
    ):
        raise ProviderNotAdmitted("Provider admission denied")
    identity = (
        ProviderIdentity(
            endpoint,
            os.getenv("THERAPY_LLM_MODEL_REVISION"),
            os.getenv("THERAPY_LLM_RETENTION_POLICY"),
        )
        if endpoint is not None else None
    )
    admit_provider(dispatch, identity, metadata_only_supported=identity is not None)
    active_admitted_provider.set(identity)


async def _post_with_metadata(
    endpoint: str,
    payload: dict[str, object],
    decode: Callable[[httpx.Response], str],
    *,
    headers: dict[str, str] | None,
) -> str:
    capture = active_metadata_capture.get()
    identity = active_admitted_provider.get()
    if (
        capture is None or identity is None or identity.endpoint != endpoint
        or not identity.resolved_model_revision
    ):
        raise ProviderNotAdmitted("Provider admission denied")
    with metadata_attempt(capture):
        try:
            async with httpx.AsyncClient(
                timeout=60, verify=outbound_tls_context(),
                trust_env=False, follow_redirects=False,
            ) as http:
                response = await http.post(
                    endpoint, json={**payload, "model": identity.resolved_model_revision}, headers=headers,
                )
                response.raise_for_status()
                return decode(response).strip()
        except Exception:
            raise RuntimeError("Provider request failed") from None


async def complete_with_metadata(
    endpoint: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
) -> str:
    def completion(response: httpx.Response) -> str:
        return str(response.json()["choices"][0]["message"]["content"])

    return await _post_with_metadata(endpoint, payload, completion, headers=headers)


async def messages_with_metadata(
    endpoint: str,
    system: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
) -> str:
    def completion(response: httpx.Response) -> str:
        return "".join(
            str(block["text"]) for block in response.json()["content"] if block["type"] == "text"
        )

    return await _post_with_metadata(
        endpoint,
        {"system": system, "messages": messages, "max_tokens": max_tokens},
        completion,
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        },
    )
