"""Direct completion for an admitted endpoint with metadata-only capture."""

from __future__ import annotations

import hmac
import os
import re
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
from urllib.parse import urlsplit

import httpx

from therapy.dialogue.dispatch import (
    ProviderNotAdmitted,
    active_admitted_provider,
    active_reply_dispatch,
    admit_provider,
)
from therapy.dialogue.llm_transport import post_completion
from therapy.extensions import (
    InferenceRouteUnavailable,
    LLMRoute,
    ProviderIdentity,
    ProviderQuotaOrAuthError,
)
from therapy.inference_routing import default_credential_ref, llm_key
from therapy.observability.capture_policy import (
    active_metadata_capture,
    metadata_attempt,
)
from therapy.observability.telemetry import outbound_tls_context


@lru_cache(maxsize=1)
def _default_anthropic_base_url() -> str:
    from anthropic import Anthropic, DefaultHttpxClient

    with Anthropic(
        api_key="",
        http_client=DefaultHttpxClient(verify=outbound_tls_context()),
    ) as client:
        return str(client.base_url)


def anthropic_messages_endpoint(base_url: str | None = None) -> str:
    root = base_url or os.getenv("ANTHROPIC_BASE_URL") or _default_anthropic_base_url()
    return root.rstrip("/") + "/v1/messages"


_active_admitted_key: ContextVar[str | None] = ContextVar("active_admitted_key", default=None)


def _credential_matcher(api_key: str | None) -> Callable[[bytes], bool] | None:
    if not api_key:
        return None
    expected = api_key.encode("utf-8")
    return lambda candidate: hmac.compare_digest(expected, candidate)


def _extract_sent_key(headers: Mapping[str, str] | None) -> str | None:
    if not headers:
        return None
    found: list[str] = []
    for name, value in headers.items():
        lowered = name.lower()
        if lowered == "x-api-key":
            found.append(value)
        elif lowered == "authorization":
            if not value.startswith("Bearer "):
                return None
            found.append(value.removeprefix("Bearer "))
    return found[0] if len(found) == 1 else None


def check_completion_policy(
    endpoint: str | None, route: LLMRoute | None = None, *, api_key: str | None = None,
) -> None:
    active_admitted_provider.set(None)
    _active_admitted_key.set(None)
    dispatch = active_reply_dispatch.get()
    private = active_metadata_capture.get() is not None
    if private and (
        dispatch is None or not dispatch.override.capture_policy.metadata_only
    ):
        raise ProviderNotAdmitted("Provider admission denied")
    identity = None
    effective_key = route.api_key if route is not None else api_key
    if endpoint is not None:
        host = (urlsplit(endpoint).hostname or "").rstrip(".")
        gateway = (route is not None and route.provider == "openrouter") or (
            host == "openrouter.ai" or host.endswith(".openrouter.ai")
        )
        retention = route.retention_policy if route else os.getenv("THERAPY_LLM_RETENTION_POLICY")
        tag = (route.provider_tag or "").strip() if route else os.getenv("THERAPY_LLM_PROVIDER_TAG", "").strip()
        name = route.provider_name if route else os.getenv("THERAPY_LLM_PROVIDER_NAME", "").strip() or None
        pinned = bool(tag) and (route is not None or (
            private and gateway and retention in {"none", "zero_retention", "zero_retention_cache_approved"}
        ))
        if private and gateway and (
            not pinned or retention not in {"none", "zero_retention", "zero_retention_cache_approved"}
        ):
            raise ProviderNotAdmitted("Routing gateway requires a pinned zero-retention backend")
        credential_ref = (
            route.credential_ref if route is not None
            else (default_credential_ref("llm") if effective_key else None)
        )
        identity = ProviderIdentity(
            endpoint,
            (route.model_revision or route.model) if route else os.getenv("THERAPY_LLM_MODEL_REVISION"),
            retention, pinned_backend=tag if pinned else None, gateway_pinned=pinned,
            pinned_provider_name=name if pinned else None,
            credential_ref=credential_ref,
            credential_generation=route.credential_generation if route else "",
            credential_matches=_credential_matcher(effective_key),
        )
    admit_provider(dispatch, identity, metadata_only_supported=identity is not None)
    active_admitted_provider.set(identity)
    _active_admitted_key.set(effective_key)


class ProviderRequestFailed(RuntimeError):
    def __init__(self, status: int | None = None) -> None:
        self.status = status
        super().__init__("Provider request failed" if status is None else f"provider_http_{status}")


def _provider_slug(value: str) -> str:
    return re.sub(r"[\s_-]+", "-", value.strip().casefold())


async def _post_with_metadata(
    endpoint: str,
    payload: dict[str, object],
    decode: Callable[[httpx.Response], str],
    *,
    headers: dict[str, str] | None,
    route: LLMRoute | None,
) -> str:
    capture = active_metadata_capture.get()
    identity = active_admitted_provider.get()
    if identity is None or identity.endpoint != endpoint or not identity.resolved_model_revision:
        raise ProviderNotAdmitted("Provider admission denied")
    if capture is None and route is None:
        raise ProviderNotAdmitted("Provider admission denied")
    if identity.credential_ref is not None:
        authorized_key = _active_admitted_key.get()
        sent_key = _extract_sent_key(headers)
        if (
            not authorized_key
            or sent_key is None
            or not hmac.compare_digest(sent_key, authorized_key)
            or identity.credential_matches is None
            or not identity.credential_matches(sent_key.encode("utf-8"))
        ):
            raise InferenceRouteUnavailable("credential_unavailable")
    body = {**payload, "model": identity.resolved_model_revision}
    dispatch = active_reply_dispatch.get()
    if identity.gateway_pinned:
        tag = identity.pinned_backend
        body["provider"] = {
            "only": [tag], "order": [tag], "allow_fallbacks": False,
            "require_parameters": True, "data_collection": "deny", "zdr": True,
        }
        body.pop("models", None)
        body.pop("route", None)
    elif route is not None and route.provider == "openrouter":
        if not (route.allow_opaque_failover and (dispatch is None or dispatch.override.allow_opaque_failover)):
            body["provider"] = {"allow_fallbacks": False}
    ollama_compat = route is not None and route.provider == "ollama" and "reasoning_effort" in body
    has_auth_header = bool(_extract_sent_key(headers)) or any(
        key.lower() in {"authorization", "x-api-key"} for key in (headers or ())
    )
    fallback_endpoint = (
        route.fallback_base_url.rstrip("/") + "/chat/completions"
        if (
            route is not None
            and route.provider == "ollama"
            and route.credential_ref is None
            and route.api_key is None
            and not has_auth_header
            and route.allow_opaque_failover
            and route.fallback_base_url
            and (dispatch is None or dispatch.override.allow_opaque_failover)
        )
        else None
    )
    if fallback_endpoint == endpoint:
        fallback_endpoint = None
    try:
        with metadata_attempt(capture) if capture is not None else nullcontext():
            try:
                response = await post_completion(
                    endpoint, body, headers, route=route, ollama_compat=ollama_compat,
                )
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if (
                    fallback_endpoint is None
                    or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500)
                ):
                    raise
                admit_provider(
                    dispatch,
                    replace(identity, endpoint=fallback_endpoint),
                    metadata_only_supported=True,
                )
                response = await post_completion(
                    fallback_endpoint, body, headers, route=route, ollama_compat=ollama_compat,
                )
            if identity.gateway_pinned:
                _verify_gateway_response(response, identity)
            return decode(response).strip()
    except (ProviderNotAdmitted, ProviderQuotaOrAuthError, InferenceRouteUnavailable):
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
    except Exception:
        status = None
    raise ProviderRequestFailed(status)


def _verify_gateway_response(response: httpx.Response, identity: ProviderIdentity) -> None:
    result = response.json()
    if result.get("model") != identity.resolved_model_revision:
        raise ProviderNotAdmitted("Routing gateway did not confirm the model")
    provider = result.get("provider")
    backend = identity.pinned_backend or ""
    names = (
        (identity.pinned_provider_name,) if identity.pinned_provider_name
        else (backend, backend.split("/", 1)[0])
    )
    if not isinstance(provider, str) or not (
        (normalized := _provider_slug(provider))
        and any(normalized == _provider_slug(name) for name in names)
    ):
        raise ProviderNotAdmitted("Routing gateway did not confirm the provider")


async def complete_with_metadata(
    endpoint: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
    route: LLMRoute | None = None,
) -> str:
    def completion(response: httpx.Response) -> str:
        return str(response.json()["choices"][0]["message"]["content"])

    return await _post_with_metadata(endpoint, payload, completion, headers=headers, route=route)


async def messages_with_metadata(
    endpoint: str,
    system: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    route: LLMRoute | None = None,
    api_key: str | None = None,
) -> str:
    def completion(response: httpx.Response) -> str:
        return "".join(
            str(block["text"]) for block in response.json()["content"] if block["type"] == "text"
        )

    key = (
        route.api_key if route is not None
        else (api_key if api_key is not None else (_active_admitted_key.get() or llm_key("anthropic")))
    )
    if not key:
        raise InferenceRouteUnavailable("credential_unavailable")
    payload: dict[str, object] = {"system": system, "messages": messages, "max_tokens": max_tokens}
    if route is not None and route.thinking_mode == "adaptive":
        payload["thinking"] = {"type": "adaptive"}
    return await _post_with_metadata(
        endpoint, payload,
        completion,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        route=route,
    )
