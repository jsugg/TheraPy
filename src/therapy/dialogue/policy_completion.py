"""Direct completion for an admitted endpoint with metadata-only capture."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain, repeat
from typing import Final, cast
from urllib.parse import urlsplit

import httpx

from therapy import llm_defaults
from therapy.dialogue.anthropic_cache import anthropic_request_with_cache
from therapy.dialogue.dispatch import (
    ProviderNotAdmitted,
    active_admitted_provider,
    active_reply_dispatch,
    admit_provider,
)
from therapy.dialogue.llm_transport import (
    open_completion_stream,
    post_completion,
    record_stream_usage,
)
from therapy.dialogue.provider_cache import chat_request_with_cache
from therapy.extensions import (
    InferenceRouteUnavailable,
    LLMRoute,
    ProviderIdentity,
    ProviderQuotaOrAuthError,
)
from therapy.inference_routing import default_credential_ref, llm_key
from therapy.knowledge.memory_search import (
    MAX_SEARCHES,
    active_memory_search,
    after_searching,
    offering_search,
)
from therapy.observability.capture_policy import (
    MetadataCapture,
    active_metadata_capture,
    metadata_attempt,
)
from therapy.observability.context import reply_milestone
from therapy.observability.telemetry import emit_event, outbound_tls_context

MAX_UNCONFIRMED_STREAM_BYTES = 65_536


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


_DENIED: Final = (InferenceRouteUnavailable, ProviderNotAdmitted, ProviderQuotaOrAuthError)
#: The pause before a model that did not answer is asked again, held at the last, and for how
#: long: a reply is given up at the 90 s of `FOREGROUND_REPLY_DEADLINE_S`.
ASK_AGAIN_S: Final = (0.5, 1.0, 2.0, 4.0, 5.0)
ASK_AGAIN_FOR_S: Final = 90.0


def may_answer_later(error: BaseException) -> bool:
    """Nobody answered, or the provider said "not now". Any other refusal is its answer."""
    cause = error.__cause__ or error
    if isinstance(error, _DENIED) or isinstance(cause, _DENIED):
        return False
    status = getattr(error, "status_code", getattr(error, "status", None))
    if isinstance(status, int):
        return getattr(error, "code", None) != "insufficient_quota" and (
            status >= 500 or status in {408, 409, 425, 429}
        )
    return isinstance(error, ProviderRequestFailed) or isinstance(cause, (httpx.TransportError, OSError))


async def ask_until_it_answers[T](
    ask: Callable[[], Awaitable[T]], *, failed: Callable[[], None] | None = None
) -> T:
    """Ask a model again while it does not answer. Its caller's own deadline may end that sooner.

    Only for a request nothing has been said from yet: the person goes on waiting for the reply,
    and is not asked to say again what is already known.
    """
    until = time.monotonic() + ASK_AGAIN_FOR_S
    for pause in chain(ASK_AGAIN_S, repeat(ASK_AGAIN_S[-1])):
        try:
            return await ask()
        except Exception as error:
            if time.monotonic() >= until or not may_answer_later(error):
                raise
            emit_event(
                "llm.asked_again", severity=logging.WARNING, component="dialogue", operation="answer",
                outcome="retry", error_type=type(error).__name__,
            )
        if failed is not None:
            failed()
        await asyncio.sleep(pause)
    raise AssertionError("unreachable")


def _provider_slug(value: str) -> str:
    return re.sub(r"[\s_-]+", "-", value.strip().casefold())


def _is_openrouter_endpoint(endpoint: str, route: LLMRoute | None) -> bool:
    if route is not None and route.provider == "openrouter":
        return True
    host = (urlsplit(endpoint).hostname or "").rstrip(".")
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _model_matches(model: object, identity: ProviderIdentity) -> bool:
    return (
        isinstance(model, str)
        and bool(model)
        and model == identity.resolved_model_revision
    )


def _provider_matches(provider: object, identity: ProviderIdentity) -> bool:
    if not isinstance(provider, str):
        return False
    backend = identity.pinned_backend or ""
    names = (
        (identity.pinned_provider_name,)
        if identity.pinned_provider_name
        else (backend, backend.split("/", 1)[0])
    )
    normalized = _provider_slug(provider)
    return bool(normalized) and any(normalized == _provider_slug(name) for name in names)


def _resolved_anthropic_model(
    route: LLMRoute | None, *, model: str | None = None,
) -> str:
    identity = active_admitted_provider.get()
    return (
        (route.model_revision or route.model)
        if route is not None
        else (
            model
            or (identity.resolved_model_revision if identity is not None else None)
            or os.getenv("THERAPY_LLM_MODEL_REVISION")
            or os.getenv("THERAPY_LLM_MODEL")
            or ""
        )
    )


def _anthropic_thinking_payload(
    route: LLMRoute | None, *, model: str | None = None,
) -> dict[str, object]:
    thinking = (
        route.thinking_mode
        if route is not None
        else os.getenv("THERAPY_LLM_THINKING_MODE", "off")
    )
    resolved_model = _resolved_anthropic_model(route, model=model)
    if resolved_model and llm_defaults.anthropic_thinking_always_on(resolved_model):
        extra: dict[str, object] = {"thinking": {"type": "adaptive"}}
        if thinking != "adaptive":
            extra["output_config"] = {"effort": "low"}
        return extra
    if thinking == "adaptive":
        return {"thinking": {"type": "adaptive"}}
    return {}


@dataclass(frozen=True, slots=True)
class _PreparedMetadataRequest:
    capture: MetadataCapture | None
    identity: ProviderIdentity
    body: dict[str, object]
    ollama_compat: bool
    fallback_endpoint: str | None


def _prepare_metadata_request(
    endpoint: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None,
    route: LLMRoute | None,
) -> _PreparedMetadataRequest:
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
    if "system" not in body:
        body = chat_request_with_cache(endpoint, body, route)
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
            not identity.gateway_pinned
            and route is not None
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
    return _PreparedMetadataRequest(
        capture=capture,
        identity=identity,
        body=body,
        ollama_compat=ollama_compat,
        fallback_endpoint=fallback_endpoint,
    )


async def _post_with_metadata(
    endpoint: str,
    payload: dict[str, object],
    decode: Callable[[httpx.Response], str],
    *,
    headers: dict[str, str] | None,
    route: LLMRoute | None,
) -> str:
    prepared = _prepare_metadata_request(endpoint, payload, headers=headers, route=route)
    dispatch = active_reply_dispatch.get()
    try:
        with metadata_attempt(prepared.capture) if prepared.capture is not None else nullcontext():
            try:
                response = await post_completion(
                    endpoint, prepared.body, headers, route=route, ollama_compat=prepared.ollama_compat,
                )
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if (
                    prepared.fallback_endpoint is None
                    or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500)
                ):
                    raise
                admit_provider(
                    dispatch,
                    replace(prepared.identity, endpoint=prepared.fallback_endpoint),
                    metadata_only_supported=True,
                )
                response = await post_completion(
                    prepared.fallback_endpoint, prepared.body, headers,
                    route=route, ollama_compat=prepared.ollama_compat,
                )
            if prepared.identity.gateway_pinned:
                _verify_gateway_response(response, prepared.identity)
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
    if not _model_matches(result.get("model"), identity):
        raise ProviderNotAdmitted("Routing gateway did not confirm the model")
    if not _provider_matches(result.get("provider"), identity):
        raise ProviderNotAdmitted("Routing gateway did not confirm the provider")


async def _iter_sse_events(response: httpx.Response) -> AsyncGenerator[tuple[str | None, str]]:
    event_name: str | None = None
    data_lines: list[str] = []
    lines = response.aiter_lines()
    try:
        async for raw_line in lines:
            line = raw_line.rstrip("\r")
            if not line:
                if data_lines:
                    yield event_name, "\n".join(data_lines)
                    data_lines.clear()
                event_name = None
                continue
            if line.startswith(":"):
                continue
            field, sep, value = line.partition(":")
            if not sep:
                continue
            if value.startswith(" "):
                value = value[1:]
            if field == "event":
                event_name = value
            elif field == "data":
                data_lines.append(value)
        if data_lines:
            yield event_name, "\n".join(data_lines)
    finally:
        aclose = getattr(lines, "aclose", None)
        if callable(aclose):
            result = aclose()
            if isinstance(result, Awaitable):
                await result


def _token_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _check_selected_gateway_mapping(
    mapping: dict[str, object], identity: ProviderIdentity,
) -> tuple[bool, bool]:
    confirmed_model = False
    confirmed_provider = False
    if "model" in mapping and mapping["model"] is not None:
        if not _model_matches(mapping["model"], identity):
            raise ProviderNotAdmitted("Routing gateway metadata reported unexpected model")
        confirmed_model = True
    for key in ("provider", "provider_name", "provider_slug", "tag"):
        if key in mapping and mapping[key] is not None:
            if not _provider_matches(mapping[key], identity):
                raise ProviderNotAdmitted("Routing gateway metadata reported unexpected provider")
            confirmed_provider = True
    if "endpoint" in mapping and mapping["endpoint"] is not None:
        endpoint_val = mapping["endpoint"]
        if isinstance(endpoint_val, dict):
            ep_model, ep_provider = _check_selected_gateway_mapping(
                cast(dict[str, object], endpoint_val), identity,
            )
            confirmed_model |= ep_model
            confirmed_provider |= ep_provider
        elif isinstance(endpoint_val, str):
            if not _provider_matches(endpoint_val, identity):
                raise ProviderNotAdmitted("Routing gateway metadata reported unexpected endpoint")
            confirmed_provider = True
        else:
            raise ProviderNotAdmitted("Routing gateway metadata had invalid endpoint")
    return confirmed_model, confirmed_provider


_BEDROCK_MODEL_RE = re.compile(
    r"^(?:(?:us|eu|ap|apac|ca|sa|me|af|global)\.)?([a-z][a-z0-9-]*)\.([a-z][a-z0-9._:@-]*)$",
    re.IGNORECASE,
)
_BEDROCK_REVISION_SUFFIX_RE = re.compile(r"-v\d+:\d+$", re.IGNORECASE)
_SNAPSHOT_DATE_SUFFIX_RE = re.compile(
    r"[@-](20\d{2})(?:-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])|(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01]))$"
)
_MODEL_CORE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_CLAUDE_TIER_FIRST_RE = re.compile(r"^claude-([a-z]+)-(\d+(?:[.-]\d+)*)$")
_CLAUDE_VERSION_FIRST_RE = re.compile(r"^claude-(\d+(?:[.-]\d+)*)-([a-z]+)$")


def _parse_version_tuple(raw: str) -> tuple[int, ...] | None:
    parts = re.split(r"[.-]", raw)
    if not parts or any(not part or (len(part) > 1 and part.startswith("0")) for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _parse_model_signature(
    slug: str, *, allow_bedrock_revision: bool,
) -> tuple[tuple[object, ...], str | None] | None:
    cleaned = slug.strip()
    if not cleaned:
        return None
    if allow_bedrock_revision:
        cleaned = _BEDROCK_REVISION_SUFFIX_RE.sub("", cleaned)
    date_snapshot: str | None = None
    date_match = _SNAPSHOT_DATE_SUFFIX_RE.search(cleaned)
    if date_match is not None:
        month = date_match.group(2) or date_match.group(4)
        day = date_match.group(3) or date_match.group(5)
        date_snapshot = f"{date_match.group(1)}{month}{day}"
        cleaned = cleaned[: date_match.start()]
    core = cleaned.casefold()
    if not _MODEL_CORE_RE.fullmatch(core):
        return None
    claude_match = _CLAUDE_TIER_FIRST_RE.fullmatch(core)
    if claude_match is not None:
        version = _parse_version_tuple(claude_match.group(2))
        if version is None:
            return None
        return ("claude", claude_match.group(1), version), date_snapshot
    claude_rev_match = _CLAUDE_VERSION_FIRST_RE.fullmatch(core)
    if claude_rev_match is not None:
        version = _parse_version_tuple(claude_rev_match.group(1))
        if version is None:
            return None
        return ("claude", claude_rev_match.group(2), version), date_snapshot
    raw_tokens = re.findall(r"[a-z]+|\d+", core)
    if not raw_tokens:
        return None
    tokens: tuple[object, ...] = tuple(
        int(tok) if tok.isdigit() and not (len(tok) > 1 and tok.startswith("0")) else tok
        for tok in raw_tokens
    )
    return ("generic", tokens), date_snapshot


def _backend_model_compatible(backend_model: str, identity: ProviderIdentity) -> bool:
    """Check a backend snapshot slug against the admitted gateway model alias.

    Gateway model aliases (e.g. ``anthropic/claude-haiku-4.5``) differ in format from
    backend snapshot slugs (e.g. ``anthropic/claude-4.5-haiku-20251001`` or Bedrock
    inference IDs), so exact alias confirmation stays bound to the top-level ``model``
    field while this helper requires an exact vendor, family, and version match (plus
    exact snapshot date whenever the admitted alias specifies one).
    """
    expected = identity.resolved_model_revision
    if not expected:
        return False
    if backend_model == expected:
        return True
    if "/" in expected:
        expected_vendor, expected_rest = expected.split("/", 1)
        expected_vendor = expected_vendor.strip().casefold()
        if not expected_vendor:
            return False
    else:
        expected_vendor, expected_rest = "", expected
    expected_base = expected_rest.split(":", 1)[0]
    actual_vendor = ""
    actual_slug = backend_model.strip()
    if "/" in actual_slug:
        raw_parts = actual_slug.split("/")
        if any(not part.strip() for part in raw_parts):
            return False
        parts = [part.strip() for part in raw_parts]
        if (
            len(parts) == 4
            and parts[0].casefold() in ("publishers", "accounts")
            and parts[2].casefold() == "models"
        ):
            actual_vendor = parts[1].casefold()
            actual_slug = parts[3]
        elif len(parts) == 2:
            actual_vendor = parts[0].casefold()
            actual_slug = parts[1]
        else:
            return False
    else:
        bedrock_match = _BEDROCK_MODEL_RE.fullmatch(actual_slug)
        if bedrock_match is not None:
            actual_vendor = bedrock_match.group(1).casefold()
            actual_slug = bedrock_match.group(2)
    if expected_vendor and actual_vendor != expected_vendor:
        return False
    expected_parsed = _parse_model_signature(expected_base, allow_bedrock_revision=False)
    actual_parsed = _parse_model_signature(actual_slug, allow_bedrock_revision=True)
    if expected_parsed is None or actual_parsed is None:
        return False
    expected_sig, expected_date = expected_parsed
    actual_sig, actual_date = actual_parsed
    if expected_sig != actual_sig:
        return False
    if expected_date is not None and actual_date != expected_date:
        return False
    return True


def _verify_selected_available_endpoints(
    raw_endpoints: object, identity: ProviderIdentity,
) -> bool:
    """Validate ``openrouter_metadata.endpoints.available`` entries with ``selected is True``.

    Returns True when at least one selected entry positively confirms the pinned provider.
    Never treats the backend snapshot slug in ``model`` as gateway-alias confirmation.
    """
    if not isinstance(raw_endpoints, dict):
        raise ProviderNotAdmitted("Routing gateway endpoints metadata was malformed")
    endpoints = cast(dict[str, object], raw_endpoints)
    if "available" not in endpoints or endpoints["available"] is None:
        return False
    raw_available = endpoints["available"]
    if not isinstance(raw_available, list):
        raise ProviderNotAdmitted("Routing gateway available endpoints metadata was malformed")
    selected_providers: list[str] = []
    for raw_entry in cast(list[object], raw_available):
        if not isinstance(raw_entry, dict):
            raise ProviderNotAdmitted("Routing gateway endpoint entry was malformed")
        entry = cast(dict[str, object], raw_entry)
        raw_selected = entry.get("selected")
        if raw_selected is not None and not isinstance(raw_selected, bool):
            raise ProviderNotAdmitted("Routing gateway endpoint selection flag was malformed")
        if raw_selected is not True:
            continue
        entry_slug: str | None = None
        entry_base: str | None = None
        for key in ("provider", "provider_name", "provider_slug", "tag"):
            if key in entry and entry[key] is not None:
                raw_provider = entry[key]
                if not _provider_matches(raw_provider, identity):
                    raise ProviderNotAdmitted(
                        "Routing gateway selected endpoint reported unexpected provider"
                    )
                assert isinstance(raw_provider, str)
                slug = _provider_slug(raw_provider)
                base = slug.split("/", 1)[0]
                if entry_base is None:
                    entry_base = base
                    entry_slug = slug
                elif base != entry_base:
                    raise ProviderNotAdmitted(
                        "Routing gateway selected endpoint reported conflicting providers"
                    )
                elif key == "provider":
                    entry_slug = slug
        if entry_slug is not None:
            selected_providers.append(entry_slug)
        if "model" in entry and entry["model"] is not None:
            raw_ep_model = entry["model"]
            if not isinstance(raw_ep_model, str) or not raw_ep_model.strip():
                raise ProviderNotAdmitted("Routing gateway selected endpoint reported invalid model")
            if not _backend_model_compatible(raw_ep_model, identity):
                raise ProviderNotAdmitted(
                    "Routing gateway selected endpoint reported incompatible model"
                )
    if not selected_providers:
        return False
    if len(set(selected_providers)) > 1:
        raise ProviderNotAdmitted("Routing gateway reported multiple conflicting selected providers")
    return True


def _verify_openrouter_metadata(
    meta: object, identity: ProviderIdentity,
) -> tuple[bool, bool]:
    """Validate structured OpenRouter metadata without trusting requested/summary fields."""
    if not isinstance(meta, dict):
        raise ProviderNotAdmitted("Routing gateway metadata was malformed")
    fields = cast(dict[str, object], meta)
    if fields.get("fallback_used") is True or fields.get("used_fallback") is True:
        raise ProviderNotAdmitted("Routing gateway reported fallback execution")
    raw_attempt_num = fields.get("attempt")
    if raw_attempt_num is not None and (
        type(raw_attempt_num) is not int or raw_attempt_num != 1
    ):
        raise ProviderNotAdmitted("Routing gateway reported an unexpected attempt number")
    has_explicit_first_attempt = type(raw_attempt_num) is int and raw_attempt_num == 1
    if "attempts" in fields and fields["attempts"] is not None:
        raw_attempts = fields["attempts"]
        if not isinstance(raw_attempts, list):
            raise ProviderNotAdmitted("Routing gateway attempts metadata was malformed")
        for raw_attempt in cast(list[object], raw_attempts):
            if not isinstance(raw_attempt, dict):
                raise ProviderNotAdmitted("Routing gateway attempt entry was malformed")
            attempt = cast(dict[str, object], raw_attempt)
            if "model" in attempt and attempt["model"] is not None:
                if not _model_matches(attempt["model"], identity):
                    raise ProviderNotAdmitted("Routing gateway reported a conflicting model attempt")
            for key in ("provider", "provider_name", "provider_slug", "tag"):
                if key in attempt and attempt[key] is not None:
                    if not _provider_matches(attempt[key], identity):
                        raise ProviderNotAdmitted(
                            "Routing gateway reported a conflicting provider attempt"
                        )
    confirmed_model, confirmed_provider = _check_selected_gateway_mapping(fields, identity)
    if "selected" in fields and fields["selected"] is not None:
        selected = fields["selected"]
        if not isinstance(selected, dict):
            raise ProviderNotAdmitted("Routing gateway selected metadata was malformed")
        sel_model, sel_provider = _check_selected_gateway_mapping(
            cast(dict[str, object], selected), identity,
        )
        confirmed_model |= sel_model
        confirmed_provider |= sel_provider
    if "endpoints" in fields and fields["endpoints"] is not None:
        endpoint_confirmed = _verify_selected_available_endpoints(fields["endpoints"], identity)
        if has_explicit_first_attempt:
            confirmed_provider |= endpoint_confirmed
    return confirmed_model, confirmed_provider


@dataclass(slots=True)
class ProviderStreamTiming:
    """First nonempty provider deltas, before framing or release checks."""

    thinking_seen: bool = False
    text_seen: bool = False

    def thinking(self) -> None:
        if not self.thinking_seen:
            self.thinking_seen = True
            reply_milestone("llm_first_thinking")

    def text(self) -> None:
        if not self.text_seen:
            self.text_seen = True
            reply_milestone("llm_first_text")


async def stream_openai_sse_response(
    response: httpx.Response,
    endpoint: str,
    payload: dict[str, object],
    *,
    identity: ProviderIdentity | None,
    route: LLMRoute | None,
    ollama_compat: bool = False,
    max_unconfirmed_bytes: int = MAX_UNCONFIRMED_STREAM_BYTES,
) -> AsyncGenerator[str]:
    """Parse an OpenAI/OpenRouter SSE stream with fail-closed gateway identity gating."""
    require_pin = identity is not None and identity.gateway_pinned
    timing = ProviderStreamTiming()
    confirmed_model = False
    confirmed_provider = False
    response_id: str | None = None
    buffered_deltas: list[str] = []
    buffered_bytes = 0
    saw_done = False
    last_usage: dict[str, object] | None = None

    try:
        async with aclosing(_iter_sse_events(response)) as events:
            async for _event_name, raw_data in events:
                stripped = raw_data.strip()
                if not stripped:
                    continue
                if stripped == "[DONE]":
                    saw_done = True
                    break
                try:
                    parsed: object = json.loads(stripped)
                except ValueError:
                    buffered_deltas.clear()
                    raise ProviderRequestFailed() from None
                if not isinstance(parsed, dict):
                    buffered_deltas.clear()
                    raise ProviderRequestFailed()
                chunk = cast(dict[str, object], parsed)
                if "error" in chunk and chunk["error"] is not None:
                    buffered_deltas.clear()
                    raise ProviderRequestFailed()

                chunk_id: str | None = None
                if "id" in chunk and chunk["id"] is not None:
                    raw_id = chunk["id"]
                    if not isinstance(raw_id, str) or not raw_id.strip():
                        if require_pin:
                            buffered_deltas.clear()
                            raise ProviderNotAdmitted("Routing gateway returned invalid generation id")
                    elif response_id is None:
                        response_id = raw_id
                        chunk_id = raw_id
                    elif raw_id != response_id:
                        if require_pin:
                            buffered_deltas.clear()
                            raise ProviderNotAdmitted("Routing gateway switched generation mid-stream")
                    else:
                        chunk_id = raw_id

                if require_pin:
                    assert identity is not None
                    has_model = "model" in chunk and chunk["model"] is not None
                    has_provider = "provider" in chunk and chunk["provider"] is not None
                    has_metadata = (
                        "openrouter_metadata" in chunk
                        and chunk["openrouter_metadata"] is not None
                    )
                    if (has_model or has_provider or has_metadata) and chunk_id is None:
                        buffered_deltas.clear()
                        raise ProviderNotAdmitted(
                            "Routing gateway omitted generation id on routing metadata chunk"
                        )
                    if has_model:
                        if not _model_matches(chunk["model"], identity):
                            buffered_deltas.clear()
                            raise ProviderNotAdmitted("Routing gateway did not confirm the model")
                        confirmed_model = True
                    if has_provider:
                        if not _provider_matches(chunk["provider"], identity):
                            buffered_deltas.clear()
                            raise ProviderNotAdmitted("Routing gateway did not confirm the provider")
                        confirmed_provider = True
                    if has_metadata:
                        meta_model, meta_provider = _verify_openrouter_metadata(
                            chunk["openrouter_metadata"], identity,
                        )
                        confirmed_model |= meta_model
                        confirmed_provider |= meta_provider

                raw_usage = chunk.get("usage")
                if isinstance(raw_usage, dict) and raw_usage:
                    last_usage = cast(dict[str, object], raw_usage)

                raw_choices = chunk.get("choices")
                first_choice: dict[str, object] | None = None
                if isinstance(raw_choices, list) and raw_choices:
                    first = cast(list[object], raw_choices)[0]
                    if isinstance(first, dict):
                        first_choice = cast(dict[str, object], first)
                        if first_choice.get("finish_reason") == "error":
                            buffered_deltas.clear()
                            raise ProviderRequestFailed()

                content: str | None = None
                if first_choice is not None:
                    raw_delta = first_choice.get("delta")
                    if isinstance(raw_delta, dict):
                        delta = cast(dict[str, object], raw_delta)
                        for key in ("reasoning_content", "reasoning"):
                            raw_reasoning = delta.get(key)
                            if isinstance(raw_reasoning, str) and raw_reasoning:
                                timing.thinking()
                                break
                        raw_content = delta.get("content")
                        if isinstance(raw_content, str) and raw_content:
                            timing.text()
                            content = raw_content

                if require_pin and content is not None and chunk_id is None:
                    buffered_deltas.clear()
                    raise ProviderNotAdmitted("Routing gateway omitted generation id on content chunk")

                if require_pin and confirmed_model and confirmed_provider and buffered_deltas:
                    for pending in buffered_deltas:
                        yield pending
                    buffered_deltas.clear()
                    buffered_bytes = 0

                if content is not None:
                    if require_pin and not (confirmed_model and confirmed_provider):
                        delta_bytes = len(content.encode("utf-8"))
                        if buffered_bytes + delta_bytes > max_unconfirmed_bytes:
                            buffered_deltas.clear()
                            raise ProviderNotAdmitted(
                                "Unconfirmed gateway stream exceeded buffer limit"
                            )
                        buffered_deltas.append(content)
                        buffered_bytes += delta_bytes
                    else:
                        yield content
    finally:
        buffered_deltas.clear()

    if require_pin and (response_id is None or not (confirmed_model and confirmed_provider)):
        raise ProviderNotAdmitted("Routing gateway did not confirm model and provider")
    if not saw_done:
        raise ProviderRequestFailed()

    if last_usage is not None:
        raw_prompt_details = last_usage.get("prompt_tokens_details")
        prompt_details = (
            cast(dict[str, object], raw_prompt_details)
            if isinstance(raw_prompt_details, dict)
            else {}
        )
        raw_cost = last_usage.get("cost")
        cost = (
            float(raw_cost)
            if isinstance(raw_cost, int | float)
            and not isinstance(raw_cost, bool)
            and math.isfinite(raw_cost)
            else None
        )
        await record_stream_usage(
            endpoint,
            payload,
            route=route,
            input_tokens=_token_int(last_usage.get("input_tokens", last_usage.get("prompt_tokens"))),
            output_tokens=_token_int(
                last_usage.get("output_tokens", last_usage.get("completion_tokens"))
            ),
            cache_creation_tokens=_token_int(last_usage.get("cache_creation_input_tokens")),
            cache_read_tokens=_token_int(
                last_usage.get("cache_read_input_tokens", prompt_details.get("cached_tokens"))
            ),
            reported_cost_usd=cost,
            ollama_compat=ollama_compat,
        )


async def stream_anthropic_sse_response(
    response: httpx.Response,
    endpoint: str,
    payload: dict[str, object],
    *,
    expected_model: str | None,
    route: LLMRoute | None,
) -> AsyncGenerator[str]:
    """Parse an Anthropic direct SSE stream, yielding only verified text_delta blocks."""
    timing = ProviderStreamTiming()
    confirmed_model = False
    message_stopped = False
    block_types: dict[int, str] = {}
    tokens = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    observed_usage = False

    def _merge_usage(raw_usage: object) -> None:
        nonlocal observed_usage
        if not isinstance(raw_usage, dict):
            return
        usage = cast("dict[str, object]", raw_usage)
        for name, prior in tokens.items():
            count = usage.get(name)
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                observed_usage = True
                tokens[name] = max(prior, count)

    try:
        async with aclosing(_iter_sse_events(response)) as events:
            async for event_name, raw_data in events:
                stripped = raw_data.strip()
                if not stripped:
                    continue
                try:
                    parsed: object = json.loads(stripped)
                except ValueError:
                    raise ProviderRequestFailed() from None
                if not isinstance(parsed, dict):
                    raise ProviderRequestFailed()
                event = cast(dict[str, object], parsed)
                raw_type = event.get("type")
                etype = raw_type if isinstance(raw_type, str) else event_name
                if etype == "ping":
                    continue
                if etype == "error" or ("error" in event and event["error"] is not None):
                    raise ProviderRequestFailed()
                if etype == "message_start":
                    if confirmed_model:
                        raise ProviderNotAdmitted("Anthropic stream emitted duplicate message_start")
                    raw_msg = event.get("message")
                    if not isinstance(raw_msg, dict):
                        raise ProviderNotAdmitted("Anthropic stream omitted message_start payload")
                    msg = cast(dict[str, object], raw_msg)
                    model = msg.get("model")
                    if expected_model and (not isinstance(model, str) or model != expected_model):
                        raise ProviderNotAdmitted("Anthropic stream did not confirm the model")
                    confirmed_model = True
                    reply_milestone("llm_message_start")
                    _merge_usage(msg.get("usage"))
                elif etype == "content_block_start":
                    if not confirmed_model:
                        raise ProviderNotAdmitted("Anthropic content block arrived before message_start")
                    raw_index = event.get("index")
                    raw_block = event.get("content_block")
                    if isinstance(raw_block, dict):
                        block = cast(dict[str, object], raw_block)
                        raw_block_type = block.get("type")
                        if isinstance(raw_index, int) and not isinstance(raw_index, bool) and isinstance(raw_block_type, str):
                            block_types[raw_index] = raw_block_type
                        if raw_block_type == "text":
                            initial_text = block.get("text")
                            if isinstance(initial_text, str) and initial_text:
                                timing.text()
                                yield initial_text
                elif etype == "content_block_delta":
                    if not confirmed_model:
                        raise ProviderNotAdmitted("Anthropic delta arrived before message_start")
                    raw_index = event.get("index")
                    raw_delta = event.get("delta")
                    if not isinstance(raw_delta, dict):
                        continue
                    delta = cast(dict[str, object], raw_delta)
                    thinking = delta.get("thinking")
                    if delta.get("type") == "thinking_delta" and isinstance(thinking, str) and thinking:
                        timing.thinking()
                    if (
                        isinstance(raw_index, int)
                        and not isinstance(raw_index, bool)
                        and block_types.get(raw_index) in ("thinking", "redacted_thinking", "tool_use")
                    ):
                        continue
                    if delta.get("type") == "text_delta":
                        text = delta.get("text")
                        if isinstance(text, str) and text:
                            timing.text()
                            yield text
                elif etype == "content_block_stop":
                    if not confirmed_model:
                        raise ProviderNotAdmitted(
                            "Anthropic content block stop arrived before message_start"
                        )
                elif etype == "message_delta":
                    if not confirmed_model:
                        raise ProviderNotAdmitted("Anthropic message_delta arrived before message_start")
                    _merge_usage(event.get("usage"))
                elif etype == "message_stop":
                    if not confirmed_model:
                        raise ProviderRequestFailed()
                    message_stopped = True
                    break

        if not confirmed_model:
            raise ProviderNotAdmitted("Anthropic stream ended without model confirmation")
        if not message_stopped:
            raise ProviderRequestFailed()
    finally:
        if confirmed_model and observed_usage:
            await asyncio.shield(record_stream_usage(
                endpoint,
                payload,
                route=route,
                input_tokens=tokens["input_tokens"],
                output_tokens=tokens["output_tokens"],
                cache_creation_tokens=tokens["cache_creation_input_tokens"],
                cache_read_tokens=tokens["cache_read_input_tokens"],
            ))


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


async def stream_complete_with_metadata(
    endpoint: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
    route: LLMRoute | None = None,
    max_unconfirmed_bytes: int = MAX_UNCONFIRMED_STREAM_BYTES,
) -> AsyncGenerator[str]:
    prepared = _prepare_metadata_request(endpoint, payload, headers=headers, route=route)
    dispatch = active_reply_dispatch.get()
    body = {**prepared.body, "stream": True}
    request_headers = dict(headers) if headers else {}
    if _is_openrouter_endpoint(endpoint, route) or prepared.identity.gateway_pinned:
        body["stream_options"] = {"include_usage": True}
        body["usage"] = {"include": True}
        request_headers["X-OpenRouter-Metadata"] = "enabled"
    elif route is None or route.provider != "ollama":
        body.setdefault("stream_options", {"include_usage": True})

    yielded_any = False
    try:
        with metadata_attempt(prepared.capture) if prepared.capture is not None else nullcontext():
            active_endpoint = endpoint
            try:
                async with open_completion_stream(
                    active_endpoint, body, request_headers,
                    route=route, ollama_compat=prepared.ollama_compat,
                ) as response:
                    async with aclosing(
                        stream_openai_sse_response(
                            response, active_endpoint, body,
                            identity=prepared.identity, route=route,
                            ollama_compat=prepared.ollama_compat,
                            max_unconfirmed_bytes=max_unconfirmed_bytes,
                        )
                    ) as deltas:
                        async for delta in deltas:
                            yielded_any = True
                            yield delta
                    return
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if (
                    yielded_any
                    or prepared.fallback_endpoint is None
                    or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500)
                ):
                    raise
                active_endpoint = prepared.fallback_endpoint
                admit_provider(
                    dispatch,
                    replace(prepared.identity, endpoint=active_endpoint),
                    metadata_only_supported=True,
                )
            async with open_completion_stream(
                active_endpoint, body, request_headers,
                route=route, ollama_compat=prepared.ollama_compat,
            ) as response:
                async with aclosing(
                    stream_openai_sse_response(
                        response, active_endpoint, body,
                        identity=prepared.identity, route=route,
                        ollama_compat=prepared.ollama_compat,
                        max_unconfirmed_bytes=max_unconfirmed_bytes,
                    )
                ) as deltas:
                    async for delta in deltas:
                        yield delta
    except (
        ProviderNotAdmitted,
        ProviderQuotaOrAuthError,
        InferenceRouteUnavailable,
        ProviderRequestFailed,
    ):
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise ProviderRequestFailed(status) from None
    except Exception:
        raise ProviderRequestFailed(None) from None


async def messages_with_metadata(
    endpoint: str,
    system: str | Sequence[Mapping[str, object]],
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    route: LLMRoute | None = None,
    api_key: str | None = None,
    cache_user: bool = False,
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
    resolved_model = _resolved_anthropic_model(route)
    payload: dict[str, object] = {
        **({"model": resolved_model} if resolved_model else {}),
        "system": system,
        "messages": messages,
        "max_tokens": max_tokens,
        **_anthropic_thinking_payload(route, model=resolved_model or None),
    }
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
    }
    search = active_memory_search.get()
    if search is None:
        return await _post_with_metadata(
            endpoint, anthropic_request_with_cache(payload, route, cache_user=cache_user),
            completion, headers=headers, route=route,
        )
    payload = offering_search(payload)
    for searches in range(1, MAX_SEARCHES + 2):
        content: list[dict[str, object]] = []

        def read(response: httpx.Response, into: list[dict[str, object]] = content) -> str:
            into.extend(response.json()["content"])
            return completion(response)

        request = anthropic_request_with_cache(payload, route, cache_user=cache_user)
        text = await _post_with_metadata(endpoint, request, read, headers=headers, route=route)
        follow_up = await after_searching(
            request, [block for block in content if block["type"] != "text"],
            search, last=searches == MAX_SEARCHES,
        )
        if follow_up is None:
            return text
        payload = follow_up
    raise ProviderRequestFailed()


async def stream_messages_with_metadata(
    endpoint: str,
    system: str | Sequence[Mapping[str, object]],
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    route: LLMRoute | None = None,
    api_key: str | None = None,
) -> AsyncGenerator[str]:
    key = (
        route.api_key if route is not None
        else (api_key if api_key is not None else (_active_admitted_key.get() or llm_key("anthropic")))
    )
    if not key:
        raise InferenceRouteUnavailable("credential_unavailable")
    resolved_model = _resolved_anthropic_model(route)
    payload: dict[str, object] = {
        **({"model": resolved_model} if resolved_model else {}),
        "system": system,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        **_anthropic_thinking_payload(route, model=resolved_model or None),
    }
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "accept": "text/event-stream",
    }
    prepared = _prepare_metadata_request(
        endpoint, anthropic_request_with_cache(payload, route), headers=headers, route=route,
    )
    try:
        with metadata_attempt(prepared.capture) if prepared.capture is not None else nullcontext():
            async with open_completion_stream(
                endpoint, prepared.body, headers, route=route,
            ) as response:
                async with aclosing(
                    stream_anthropic_sse_response(
                        response, endpoint, prepared.body,
                        expected_model=prepared.identity.resolved_model_revision,
                        route=route,
                    )
                ) as deltas:
                    async for delta in deltas:
                        yield delta
    except (
        ProviderNotAdmitted,
        ProviderQuotaOrAuthError,
        InferenceRouteUnavailable,
        ProviderRequestFailed,
    ):
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise ProviderRequestFailed(status) from None
    except Exception:
        raise ProviderRequestFailed(None) from None
