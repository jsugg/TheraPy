"""Direct completion for an admitted endpoint with metadata-only capture."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from functools import lru_cache
from urllib.parse import urlsplit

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
    active_admitted_provider.set(None)
    dispatch = active_reply_dispatch.get()
    private = active_metadata_capture.get() is not None
    if private and (
        dispatch is None or not dispatch.override.capture_policy.metadata_only
    ):
        raise ProviderNotAdmitted("Provider admission denied")
    identity = None
    if endpoint is not None:
        host = (urlsplit(endpoint).hostname or "").rstrip(".")
        gateway = host == "openrouter.ai" or host.endswith(".openrouter.ai")
        retention = os.getenv("THERAPY_LLM_RETENTION_POLICY")
        tag = os.getenv("THERAPY_LLM_PROVIDER_TAG", "").strip()
        pinned = private and gateway and bool(tag) and retention in {"none", "zero_retention"}
        if private and gateway and not pinned:
            raise ProviderNotAdmitted("Routing gateway requires a pinned zero-retention backend")
        identity = ProviderIdentity(
            endpoint, os.getenv("THERAPY_LLM_MODEL_REVISION"), retention,
            pinned_backend=tag if pinned else None, gateway_pinned=pinned,
            pinned_provider_name=(os.getenv("THERAPY_LLM_PROVIDER_NAME", "").strip() or None) if pinned else None,
        )
    admit_provider(dispatch, identity, metadata_only_supported=identity is not None)
    active_admitted_provider.set(identity)


def _provider_slug(value: str) -> str:
    return re.sub(r"[\s_-]+", "-", value.strip().casefold())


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
    body = {**payload, "model": identity.resolved_model_revision}
    if identity.gateway_pinned:
        tag = identity.pinned_backend
        body["provider"] = {
            "only": [tag], "order": [tag], "allow_fallbacks": False,
            "require_parameters": True, "data_collection": "deny", "zdr": True,
        }
        body.pop("models", None)
        body.pop("route", None)
    with metadata_attempt(capture):
        try:
            async with httpx.AsyncClient(
                timeout=60, verify=outbound_tls_context(),
                trust_env=False, follow_redirects=False,
            ) as http:
                response = await http.post(
                    endpoint, json=body, headers=headers,
                )
                response.raise_for_status()
                if identity.gateway_pinned:
                    result = response.json()
                    revision = identity.resolved_model_revision
                    model = result.get("model")
                    if not isinstance(model, str) or not model or model not in (revision, revision.split(":", 1)[0]):
                        raise ProviderNotAdmitted("Routing gateway did not confirm the model")
                    if "provider" in result:
                        provider = result["provider"]
                        backend = identity.pinned_backend or ""
                        names = (
                            (identity.pinned_provider_name,) if identity.pinned_provider_name
                            else (backend, backend.split("/", 1)[0])
                        )
                        if not isinstance(provider, str) or not (
                            (normalized := _provider_slug(provider))
                            and any(normalized == _provider_slug(name) for name in names)
                        ):
                            raise ProviderNotAdmitted("Routing gateway returned a different provider")
                return decode(response).strip()
        except ProviderNotAdmitted:
            raise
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
