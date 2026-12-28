"""Resolve inference routes and enforce extension hooks at provider boundaries."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import os
import socket
import stat
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx

from therapy import extensions, llm_defaults
from therapy.extensions import (
    CredentialSlot,
    InferencePurpose,
    InferenceRouteUnavailable,
    LLMRoute,
    LLMUsageReport,
    ProviderQuotaOrAuthError,
    RouteSlot,
    SpeechProviderIdentity,
    SpeechSlot,
    STTRoute,
    STTUsageReport,
    TTSRoute,
    TTSUsageReport,
)


def canonical_account_id(account_id: str, data_dir: Path) -> str:
    from therapy.lifecycle import account_for_root
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID

    return account_for_root(data_dir) if account_id == DEFAULT_ACCOUNT_ID else account_id


def _route_forbids_local(route: object) -> bool:
    return (
        isinstance(route, (TTSRoute, STTRoute))
        and route.provider not in ("kokoro", "local")
        and not route.allow_local_fallback
    )


def _resolve[T](resolvers: Iterable[Callable[[], T | None]]) -> T | None:
    selected: T | None = None
    first_failure: InferenceRouteUnavailable | None = None
    strict_failure: InferenceRouteUnavailable | None = None
    forbid_local = False
    for resolve in resolvers:
        try:
            route = resolve()
        except InferenceRouteUnavailable as error:
            failure = InferenceRouteUnavailable(
                error.reason,
                allow_local_fallback=error.allow_local_fallback,
                route_stamp=error.route_stamp,
            )
            if first_failure is None:
                first_failure = failure
            if not failure.allow_local_fallback:
                forbid_local = True
                if strict_failure is None:
                    strict_failure = failure
            continue
        except Exception:
            failure = InferenceRouteUnavailable("resolver_error", allow_local_fallback=False)
            forbid_local = True
            if first_failure is None:
                first_failure = failure
            if strict_failure is None:
                strict_failure = failure
            continue
        if route is None:
            continue
        if _route_forbids_local(route):
            forbid_local = True
        if selected is not None:
            forbid_local = True
            if strict_failure is None:
                strict_failure = InferenceRouteUnavailable("multiple_routes", allow_local_fallback=False)
        else:
            selected = route
    if strict_failure is not None:
        raise strict_failure
    if first_failure is not None:
        if forbid_local:
            raise InferenceRouteUnavailable(first_failure.reason, allow_local_fallback=False)
        raise first_failure
    return selected


def resolve_llm(account_id: str, purpose: InferencePurpose) -> LLMRoute | None:
    route = _resolve(
        lambda hook=hook: hook(account_id, purpose)
        for policy in extensions.worker_policies() if (hook := policy.resolve_llm) is not None
    )
    if route is not None and route.provider == "ollama":
        default_model = (
            route.validated_server_model
            if route.validated_server_model is not None
            else (os.environ.get("THERAPY_LLM_MODEL") or llm_defaults.OLLAMA_MODEL)
        )
        direct_base = llm_defaults.ollama_direct_base_url()
        server_urls = (
            route.validated_server_origins
            if route.validated_server_origins is not None
            else (os.environ.get("OLLAMA_BASE_URL") or llm_defaults.OLLAMA_BASE_URL, direct_base)
        )
        effective_model = route.model_revision or route.model
        if route.model != default_model or effective_model != default_model:
            try:
                target_origin = ollama_origin(route.base_url or direct_base)
            except ValueError:
                raise InferenceRouteUnavailable("not_admitted") from None
            if target_origin in safe_ollama_origins(*server_urls):
                raise InferenceRouteUnavailable("not_admitted")
    return route


def chat_provider(data_dir: Path) -> str | None:
    """Who answers the account stored here, or None while its route is unavailable."""
    from therapy.lifecycle import account_for_root

    try:
        route = resolve_llm(account_for_root(data_dir), "chat")
    except InferenceRouteUnavailable:
        return None
    return route.provider if route else os.environ.get("THERAPY_LLM", "anthropic")


_LOGGER = logging.getLogger(__name__)


def resolve_tts(account_id: str) -> TTSRoute | None:
    return _resolve(
        lambda hook=hook: hook(account_id)
        for hook in extensions.tts_route_resolvers()
    )


def resolve_stt(account_id: str) -> STTRoute | None:
    return _resolve(
        lambda hook=hook: hook(account_id)
        for policy in extensions.worker_policies() if (hook := policy.resolve_stt) is not None
    )


def _alternate_speech_route[R: (TTSRoute, STTRoute)](
    account_id: str, slot: SpeechSlot, route: R, resolve: Callable[[str], R | None],
) -> R | None:
    if not route.credential_pool or route.provider != "elevenlabs" or not route.credential_ref:
        return None
    try:
        require_route_current(account_id, slot, route.route_stamp)
        other = resolve(account_id)
        if (
            other is None or not other.api_key or not other.credential_ref
            or other.credential_ref == route.credential_ref or not other.credential_generation
            or other.api_key == route.api_key
        ):
            return None
        if replace(
            route, api_key=other.api_key, credential_ref=other.credential_ref,
            credential_generation=other.credential_generation, route_stamp=other.route_stamp,
        ) != other:
            return None
        require_route_current(account_id, slot, other.route_stamp)
        require_credential("tts" if slot == "tts" else "stt", other.credential_ref, other.credential_generation)
        return other
    except InferenceRouteUnavailable:
        return None


def alternate_tts_route(account_id: str, route: TTSRoute) -> TTSRoute | None:
    return _alternate_speech_route(account_id, "tts", route, resolve_tts)


def alternate_stt_route(
    account_id: str, route: STTRoute, slot: Literal["live_stt", "batch_stt"] = "live_stt",
) -> STTRoute | None:
    return _alternate_speech_route(account_id, slot, route, resolve_stt)


_MAX_LLM_FAILOVER_ATTEMPTS = 8


def same_pooled_llm_route(first: LLMRoute | None, second: LLMRoute | None) -> bool:
    """True when two routes differ only by pooled credential and stamp."""
    if first is None or second is None:
        return False
    if first == second:
        return True
    if not (first.credential_pool and second.credential_pool):
        return False
    if not (
        first.credential_ref and second.credential_ref
        and first.credential_generation and second.credential_generation
        and second.api_key
    ):
        return False
    return (
        replace(
            first,
            api_key=second.api_key,
            credential_ref=second.credential_ref,
            credential_generation=second.credential_generation,
            route_stamp=second.route_stamp,
        )
        == second
    )


def alternate_llm_route(
    account_id: str,
    purpose: InferencePurpose,
    route: LLMRoute,
    *,
    tried: set[tuple[str, str]] | None = None,
) -> LLMRoute | None:
    if (
        not route.credential_pool
        or route.provider == "ollama"
        or not route.credential_ref
    ):
        return None
    try:
        require_route_current(account_id, purpose, route.route_stamp)
        other = resolve_llm(account_id, purpose)
        if (
            other is None
            or not other.api_key
            or not other.credential_ref
            or other.credential_ref == route.credential_ref
            or not other.credential_generation
            or other.api_key == route.api_key
        ):
            return None
        if tried is not None and (other.credential_ref, other.credential_generation) in tried:
            return None
        if not same_pooled_llm_route(route, other):
            return None
        require_route_current(account_id, purpose, other.route_stamp)
        require_credential("llm", other.credential_ref, other.credential_generation)
        return other
    except InferenceRouteUnavailable:
        return None


def retry_llm_route(
    account_id: str,
    purpose: InferencePurpose,
    route: LLMRoute | None,
    error: ProviderQuotaOrAuthError | InferenceRouteUnavailable,
    tried: set[tuple[str, str]],
    *,
    already_reported: bool = False,
) -> LLMRoute | None:
    if (
        route is None
        or not route.credential_pool
        or not route.credential_ref
    ):
        return None
    tried.add((route.credential_ref, route.credential_generation))
    if isinstance(error, ProviderQuotaOrAuthError):
        if not already_reported:
            report_provider_status("llm", route.credential_ref, route.credential_generation, error)
    elif error.reason != "credential_unavailable":
        return None
    if len(tried) >= _MAX_LLM_FAILOVER_ATTEMPTS:
        return None
    return alternate_llm_route(account_id, purpose, route, tried=tried)


def canonical_host(host: str) -> str:
    stripped = host.strip().rstrip(".")
    if not stripped:
        return ""
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    lowered = stripped.lower()
    try:
        address: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(lowered)
    except ValueError:
        try:
            address = ipaddress.IPv4Address(socket.inet_aton(lowered))
        except OSError:
            try:
                raw_host = httpx.URL(f"http://{stripped}").raw_host.decode("ascii").rstrip(".").lower()
                return raw_host or lowered
            except (httpx.InvalidURL, ValueError):
                return lowered
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return str(address)


def is_loopback_host(host: str) -> bool:
    normalized = canonical_host(host)
    if not normalized:
        return False
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def origin(endpoint: str) -> tuple[str, str, int | None]:
    parts = urlsplit(endpoint)
    scheme = parts.scheme.lower()
    raw_host = parts.hostname or ""
    try:
        if parsed_host := httpx.URL(endpoint).raw_host:
            raw_host = parsed_host.decode("ascii")
    except (httpx.InvalidURL, ValueError):
        pass
    return (
        scheme,
        canonical_host(raw_host),
        parts.port or {"http": 80, "https": 443, "ws": 80, "wss": 443}.get(scheme),
    )


def ollama_origin(endpoint: str) -> tuple[str, str, int | None]:
    scheme, host, port = origin(endpoint)
    return scheme, ("loopback" if is_loopback_host(host) else host), port


def safe_ollama_origins(*endpoints: str | None) -> set[tuple[str, str, int | None]]:
    found: set[tuple[str, str, int | None]] = set()
    for endpoint in endpoints:
        if not endpoint:
            continue
        try:
            found.add(ollama_origin(endpoint))
        except ValueError:
            continue
    return found


def require_route_current(account_id: str, slot: RouteSlot, stamp: str) -> None:
    try:
        if all(
            hook(account_id, slot, stamp)
            for policy in extensions.worker_policies() if (hook := policy.is_route_current) is not None
        ):
            return
    except Exception:
        pass
    raise InferenceRouteUnavailable("route_revoked")


def require_credential(slot: CredentialSlot, ref: str | None, generation: str) -> None:
    try:
        if ref is None or all(
            hook(slot, ref, generation)
            for policy in extensions.worker_policies() if (hook := policy.is_credential_available) is not None
        ):
            return
    except Exception:
        pass
    raise InferenceRouteUnavailable("credential_unavailable")


def require_speech_admission(account_id: str, identity: SpeechProviderIdentity) -> None:
    try:
        if all(
            hook(account_id, identity)
            for policy in extensions.worker_policies() if (hook := policy.admit_speech_provider) is not None
        ):
            return
    except Exception:
        pass
    raise InferenceRouteUnavailable("not_admitted")


def report_provider_status(
    slot: CredentialSlot, ref: str | None, generation: str, error: ProviderQuotaOrAuthError,
) -> None:
    if ref is None:
        return
    for policy in extensions.worker_policies():
        if policy.report_provider_status is not None:
            try:
                policy.report_provider_status(slot, ref, generation, error.status, error.retry_after_s)
            except Exception:
                continue


def report_llm_usage(report: LLMUsageReport) -> None:
    if report.reported_cost_usd is None and not (
        report.input_tokens or report.output_tokens or report.cache_creation_tokens or report.cache_read_tokens
    ):
        return
    for policy in extensions.worker_policies():
        try:
            if policy.record_llm_usage is not None:
                policy.record_llm_usage(report)
        except Exception:
            continue


def report_tts_usage(report: TTSUsageReport, *, raise_on_error: bool = False) -> None:
    from therapy.observability.logging import emit_event

    first_error: Exception | None = None
    for policy in extensions.worker_policies():
        if policy.record_tts_usage is None:
            continue
        try:
            policy.record_tts_usage(report)
        except Exception as exc:
            if first_error is None:
                first_error = exc
            _LOGGER.warning("tts usage report failed (%s)", type(exc).__name__)
            emit_event(
                "tts.usage_report",
                severity=logging.WARNING,
                component="tts",
                operation="usage_report",
                outcome="error",
                error_type=type(exc).__name__,
            )
    if first_error is not None and raise_on_error:
        raise first_error


def note_tts_usage_spool_failure(exc: Exception) -> None:
    from therapy.observability.logging import emit_event

    _LOGGER.warning(
        "tts usage spool write failed (%s); delivering in memory", type(exc).__name__
    )
    emit_event(
        "tts.usage_report",
        severity=logging.WARNING,
        component="tts",
        operation="usage_report",
        outcome="spool_failed",
        error_type=type(exc).__name__,
    )


def report_tts_usage_after_spool_failure(
    report: TTSUsageReport, exc: Exception
) -> None:
    """Deliver a receipt whose spool write failed, right on the calling thread."""
    note_tts_usage_spool_failure(exc)
    report_tts_usage(report)


def has_stt_usage_recorder() -> bool:
    return any(policy.record_stt_usage is not None for policy in extensions.worker_policies())


def report_stt_usage(report: STTUsageReport) -> None:
    if (
        isinstance(report.audio_seconds, bool)
        or not math.isfinite(report.audio_seconds)
        or report.audio_seconds <= 0
    ):
        return
    for policy in extensions.worker_policies():
        if policy.record_stt_usage is None:
            continue
        try:
            policy.record_stt_usage(report)
        except (Exception, asyncio.CancelledError) as exc:
            _LOGGER.warning("stt usage report failed (%s)", type(exc).__name__)


def _secret_file(path: Path) -> str:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Invalid credential path")
    owners = {0, os.geteuid()}
    with ExitStack() as stack:
        parent = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        for part in path.parts[1:-1]:
            parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
            info = os.fstat(parent)
            if info.st_uid not in owners or info.st_mode & 0o022:
                raise ValueError("Untrusted credential directory")
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid not in owners or info.st_mode & 0o077:
            raise ValueError("Untrusted credential file")
        key = os.read(fd, 16_385)
        if len(key) > 16_384:
            raise ValueError("Credential too large")
        return key.decode().strip()


def environment_key(
    file_var: str, key_var: str, environ: Mapping[str, str] = os.environ,
) -> str | None:
    path = environ.get(file_var)
    if not path:
        return environ.get(key_var) or None
    try:
        key = _secret_file(Path(path))
        if key:
            return key
    except (ValueError, OSError):
        pass
    raise InferenceRouteUnavailable("credential_unavailable")


def llm_key(provider: str) -> str | None:
    key_var = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "openai_compatible": "OPENAI_API_KEY",
    }.get(provider)
    if key_var is None:
        return None
    if provider == os.getenv("THERAPY_LLM", "anthropic").lower():
        return environment_key("THERAPY_LLM_API_KEY_FILE", key_var)
    return os.getenv(key_var) or None


def default_credential_ref(slot: CredentialSlot) -> str | None:
    return os.getenv({
        "llm": "THERAPY_LLM_CREDENTIAL_REF",
        "tts": "THERAPY_ELEVENLABS_TTS_CREDENTIAL_REF",
        "stt": "THERAPY_ELEVENLABS_STT_CREDENTIAL_REF",
    }[slot]) or None


async def resolve_chat_route(account_id: str) -> LLMRoute | None:
    return await asyncio.to_thread(resolve_llm, account_id, "chat")


def report_speech_status(
    slot: CredentialSlot, ref: str | None, generation: str, status: int | None, retry_after_s: float | None = None,
) -> None:
    if status == 401 or status == 402 or status == 403 or status == 429:
        report_provider_status(slot, ref, generation, ProviderQuotaOrAuthError(status, retry_after_s=retry_after_s))


def voice_account_id(account_id: str) -> str:
    return canonical_account_id(account_id, Path(os.getenv("THERAPY_DATA_DIR", "data")))


def stt_route_is_current(account_id: str, stamp: str | None) -> bool:
    try:
        if stamp is None:
            require_route_current(account_id, "live_stt", "")
            return resolve_stt(account_id) is None
        require_route_current(account_id, "live_stt", stamp)
    except InferenceRouteUnavailable:
        return False
    return True


def extension_manages_cooldowns() -> bool:
    return any(
        policy.is_credential_available is not None and policy.report_provider_status is not None
        for policy in extensions.worker_policies()
    )


def local_speech_permitted(
    account_id: str,
    slot: SpeechSlot,
    *,
    route_stamp: str | None = None,
) -> bool:
    policies = extensions.worker_policies()
    if not policies:
        return True
    provider = "kokoro" if slot == "tts" else "local"
    has_resolver = any(
        (policy.resolve_tts if slot == "tts" else policy.resolve_stt) is not None
        for policy in policies
    )
    if has_resolver:
        try:
            route = resolve_tts(account_id) if slot == "tts" else resolve_stt(account_id)
        except InferenceRouteUnavailable as error:
            if not error.allow_local_fallback:
                return False
            route = None
        if route is not None and route.provider != provider and not route.allow_local_fallback:
            return False
    if any(policy.admit_speech_provider is not None for policy in policies):
        try:
            require_speech_admission(
                account_id, SpeechProviderIdentity(slot, None, provider, "local_only", None),
            )
        except InferenceRouteUnavailable:
            return False
    if route_stamp is not None:
        try:
            require_route_current(account_id, slot, route_stamp)
        except InferenceRouteUnavailable:
            return False
    return True


def local_stt_route_stamp(
    account_id: str,
    slot: Literal["live_stt", "batch_stt"],
    route: STTRoute | None = None,
) -> str | None:
    policies = extensions.worker_policies()
    has_policy = any(
        policy.resolve_stt is not None
        or policy.admit_speech_provider is not None
        or policy.is_route_current is not None
        for policy in policies
    )
    if not has_policy:
        return None
    has_current = any(policy.is_route_current is not None for policy in policies)
    fallback_stamp: str | None = None
    if route is None and any(policy.resolve_stt is not None for policy in policies):
        try:
            route = resolve_stt(account_id)
        except InferenceRouteUnavailable as error:
            if not error.allow_local_fallback:
                raise
            fallback_stamp = error.route_stamp
            route = None
    stamp = (
        route.route_stamp if route is not None
        else (fallback_stamp if fallback_stamp is not None else ("" if has_current else None))
    )
    if stamp == "" and not has_current:
        stamp = None
    if not local_speech_permitted(account_id, slot, route_stamp=stamp):
        raise InferenceRouteUnavailable("not_admitted", allow_local_fallback=False)
    return stamp
