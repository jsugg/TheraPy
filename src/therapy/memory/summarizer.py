"""Session-summary distillation, provider-swappable.

Only transcript text reaches the LLM — raw audio never leaves the data
directory. Provider selection mirrors the pipeline's `THERAPY_LLM`
convention (the Pipecat pipeline), but this module stays framework-free: the
SDK or plain HTTP, no pipeline services. Summarization runs once, at session
end, off the realtime path.
"""

import asyncio
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

import httpx

from therapy import extensions, llm_defaults
from therapy.dialogue.anthropic_cache import anthropic_request_with_cache
from therapy.dialogue.dispatch import ProviderNotAdmitted
from therapy.dialogue.provider_cache import chat_request_with_cache
from therapy.dialogue.reply_framing import answer_body
from therapy.extensions import (
    InferenceRouteUnavailable,
    LLMRoute,
    ProviderQuotaOrAuthError,
)
from therapy.inference_routing import (
    default_credential_ref,
    llm_key,
    report_provider_status,
    require_credential,
    require_route_current,
    resolve_llm,
    retry_llm_route,
)
from therapy.knowledge.wording import episode_source
from therapy.llm_compat import post_ollama_completion
from therapy.observability import clock
from therapy.observability.capture import AttemptHandle, capture_service
from therapy.observability.interactions import (
    InteractionError,
    InteractionRequest,
    InteractionResponse,
    JsonValue,
    Message,
)
from therapy.observability.model import (
    InteractionEventKind,
    InteractionOperation,
    Provider,
    normalize_enum,
)
from therapy.voice import attention

SUMMARY_PROMPT = """Summarize the conversation in concise English prose using both speakers
for context while keeping strict speaker attribution ("The user said..." vs "The companion
reflected..."). Preserve names, specific facts, stated feelings, preferences, and explicit
requests. Anchor relative dates to dated turns, respect later corrections, keep completed
events as past, and omit pretend scenarios or conditionals. Another person's preference is
never the user's. Do not add advice, diagnoses, or speculation.

When present, end with up to two short lines:
- Open threads: any emotionally significant or unfinished topic that may reward revisiting next time.
- Resonant moments: any standout realization by the user, or a moving phrase/reframe spoken by
  the companion that clearly resonated with the user (quoted verbatim with clear speaker attribution)."""

#: What the summary above is allowed to cost, in tokens, on a local model server.
SUMMARY_MAX_TOKENS = 200
#: Richer summary budget for cloud providers so open threads and resonant phrases fit cleanly.
CLOUD_SUMMARY_MAX_TOKENS = 480
# Ollama replies and summaries; typed and voice replies measured well under it.
LOCAL_REPLY_MAX_TOKENS = 512


def summary_max_tokens(provider: str | None = None) -> int:
    """Keep compact 200-token budget on local Ollama; allow richer summaries on cloud routes."""
    resolved = (provider or os.environ.get("THERAPY_LLM", "ollama")).strip().casefold()
    if resolved == "ollama":
        return SUMMARY_MAX_TOKENS
    return CLOUD_SUMMARY_MAX_TOKENS


TITLE_PROMPT = """Give this session a very short title: three to six words naming its
main topic. Write the title in {language}. If the conversation includes acute distress,
self-harm thoughts, or harsh self-criticism, gently rephrase it into calm, respectful,
recognizable wording (for example "A heavy evening") rather than repeating graphic or
painful words verbatim. Output only the title itself — no quotes, no colon or subtitle,
no trailing punctuation, no explanation. Keep it within 48 characters."""

_TITLE_LANGUAGES = {"en": "English", "es": "Spanish", "pt": "Portuguese"}
_DEFAULT_MAX_TOKENS = 500


def _runtime_value(value: object) -> object:
    """Prevent static parameter types from bypassing runtime boundary checks."""
    return value


def dominant_turn_language(turns: Sequence[Mapping[str, object]]) -> str:
    """Most frequent user-turn language code; 'en' when there are none."""
    counts: dict[str, int] = {}
    for turn in turns:
        if turn.get("role") == "user":
            code = str(turn.get("language") or "")
            if code:
                counts[code] = counts.get(code, 0) + 1
    return max(counts, key=lambda code: counts[code]) if counts else "en"


def clean_title(raw: str) -> str | None:
    """First line of LLM output, dequoted and capped; None if unusable."""
    stripped = answer_body(raw).strip()
    if not stripped:
        return None
    line = stripped.splitlines()[0].strip().strip("\"'“”«»").rstrip(".!…").strip()
    title = line.split(":", 1)[0].strip()[:48].rstrip()
    return title or None


#: Below this the conversation has nothing to summarise, so the opening line
#: the store already saved is a better title than anything the model can infer
#: — and a cheaper one. Deliberately counted in *user* turns: an assistant
#: that answered at length has not made the session more substantial.
TITLE_UPGRADE_MIN_USER_TURNS = 3


def user_turns(
    turns: Sequence[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    """Only what the person said."""
    return [turn for turn in turns if turn.get("role") == "user"]


async def entitle(
    turns: Sequence[Mapping[str, object]], *, force_gentle: bool = False
) -> str | None:
    """A short topic title in the session's dominant language.

    **The titler never sees an assistant turn.** A session was observed titled
    "Claro. Aquí soy yo, lista para ayudarte…" — the companion clearing its
    throat, promoted to the name of someone's conversation. Filtering here
    rather than prompting against it makes that outcome unreachable instead of
    unlikely: titles exist to help a person find their own thoughts again, so
    only their own words are eligible input.
    """
    from therapy.knowledge.crisis import is_sensitive_opening

    spoken = user_turns(turns)
    if not spoken:
        return None
    sensitive = any(is_sensitive_opening(str(t.get("text") or "")) for t in spoken)
    if len(spoken) < TITLE_UPGRADE_MIN_USER_TURNS and not force_gentle and not sensitive:
        return None
    language = dominant_turn_language(spoken)
    raw = await complete(
        TITLE_PROMPT.format(
            language=_TITLE_LANGUAGES.get(language, "the user's language")
        ),
        render_transcript(spoken),
        max_tokens=40,
        operation=InteractionOperation.TITLE,
    )
    return clean_title(raw)


class Summarizer(Protocol):
    """Async session summarizer interface."""

    async def summarize(self, turns: Sequence[Mapping[str, object]]) -> str:
        """Summarize transcript turns for future context."""
        ...


def render_transcript(turns: Sequence[Mapping[str, object]]) -> str:
    """One compact line per turn: `user (es, voice): …` / `assistant (en): …`."""
    lines: list[str] = []
    for turn in turns:
        role = str(turn.get("role") or "unknown")
        language = str(turn.get("language") or "unknown")
        text = str(turn.get("text") or "")
        if role == "user":
            modality = str(turn.get("modality") or "unknown")
            lines.append(f"{role} ({language}, {modality}): {text}")
        else:
            lines.append(f"{role} ({language}): {text}")
    return "\n".join(lines)


def render_memory_sources(turns: Sequence[Mapping[str, object]]) -> str:
    """Calendar dates belong to user turns, even when processing runs days later."""
    lines: list[str] = []
    for turn in user_turns(turns):
        timestamp = turn.get("ts")
        date = f"[{timestamp[:10]}] " if isinstance(timestamp, str) and timestamp else ""
        lines.append(date + render_transcript([turn]))
    return "\n".join(lines)


def render_dialogue_memory_sources(turns: Sequence[Mapping[str, object]]) -> str:
    """Render full dated user + companion dialogue for context-aware extraction and summaries."""
    lines: list[str] = []
    for turn in turns:
        role = str(turn.get("role") or "")
        if role not in {"user", "assistant"}:
            continue
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        timestamp = turn.get("ts")
        date = f"[{timestamp[:10]}] " if isinstance(timestamp, str) and timestamp else ""
        lines.append(date + render_transcript([turn]))
    return "\n".join(lines)


async def complete(
    system: str,
    user: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    operation: InteractionOperation = InteractionOperation.SUMMARY,
    session_id: str | None = None,
    turn_id: int | None = None,
    account_id: str | None = None,
    before_dispatch: Callable[[], None] | None = None,
    cache_user: bool = False,
) -> str:
    """One non-streaming completion against the configured provider.

    Shared by summarization and fact distillation — both are offline,
    single-shot calls that must not depend on the realtime pipeline.

    Every attempt is captured through the interaction journal BEFORE
    dispatch; `operation` defaults to SUMMARY only for direct
    compatibility callers — production callers pass it explicitly.
    """
    # Hard boundary: raw audio objects/bytes must be
    # unrepresentable at every cloud LLM adapter — only text crosses here.
    if not isinstance(_runtime_value(system), str) or not isinstance(
        _runtime_value(user), str
    ):
        raise TypeError(
            "LLM boundaries accept text only; raw audio/bytes are forbidden"
        )
    # Nobody is waiting on this one. Somebody may well be waiting on the reply
    # to a voice message, and on this machine the two share a model server and
    # a handful of cores, so going ahead now is time taken directly out of the
    # owner's silence — as does going ahead alongside the three sibling jobs
    # that finalizing a conversation starts in the same breath. Both waits
    # happen out here, before the journal, so that a job held back is not an
    # open attempt whose recorded duration is mostly it waiting its turn.
    async with attention.my_turn_at_the_machine(operation.value):
        if before_dispatch is not None:
            await asyncio.to_thread(before_dispatch)
        return answer_body(
            await _dispatch(
                system,
                user,
                provider=provider,
                model=model,
                base_url=base_url,
                max_tokens=max_tokens,
                cache_user=cache_user,
                operation=operation,
                session_id=session_id,
                turn_id=turn_id,
                account_id=account_id,
                before_dispatch=before_dispatch,
            )
        )


async def _dispatch(
    system: str,
    user: str,
    *,
    provider: str | None,
    model: str | None,
    base_url: str | None,
    max_tokens: int,
    operation: InteractionOperation,
    session_id: str | None,
    turn_id: int | None,
    account_id: str | None = None,
    before_dispatch: Callable[[], None] | None = None,
    cache_user: bool = False,
) -> str:
    """Resolve the provider, open the journal attempt, and make the call."""
    from therapy.dialogue.dispatch import (
        resolve_background_account_id,
        resolve_background_dispatch,
    )

    policies = extensions.worker_policies()
    if any(
        hook.resolve_llm is not None or hook.background_capture_policy is not None or hook.is_route_current is not None
        for hook in policies
    ):
        account_id = await asyncio.to_thread(resolve_background_account_id, account_id)
    route = (
        await asyncio.to_thread(resolve_llm, account_id, "background")
        if account_id is not None and any(hook.resolve_llm is not None for hook in policies)
        else None
    )
    if route is not None:
        provider, model, base_url = route.provider, route.model, route.base_url
        max_tokens = route.max_tokens or max_tokens
    provider = (provider or os.environ.get("THERAPY_LLM", "anthropic")).lower()
    if provider == "anthropic":
        resolved_model = model or llm_defaults.ANTHROPIC_MODEL
    elif provider == "ollama":
        base_url = base_url or llm_defaults.ollama_direct_base_url()
        resolved_model = (
            model
            or os.environ.get("THERAPY_LLM_MODEL")
            or llm_defaults.OLLAMA_MODEL
        )
    elif provider == "openrouter":
        base_url = base_url or "https://openrouter.ai/api/v1"
        resolved_model = (
            model or os.environ.get("THERAPY_LLM_MODEL") or llm_defaults.OPENROUTER_MODEL
        )
    elif provider == "openai_compatible":
        base_url = base_url or ("https://api.openai.com/v1" if route else os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1",
        ))
        resolved_model = model or os.getenv("THERAPY_LLM_MODEL", "gpt-4o-mini")
    else:
        raise ValueError(f"Unknown THERAPY_LLM provider: {provider!r}")

    if provider == "ollama" and max_tokens <= 0:
        raise ValueError("Ollama max_tokens must be a positive integer")

    ollama_options: dict[str, JsonValue] = {}
    if provider == "ollama":
        if route is None or route.thinking_mode in {"off", "default"}:
            ollama_options["reasoning_effort"] = "none"
        if operation in {
            InteractionOperation.SUMMARY,
            InteractionOperation.JUDGE,
            InteractionOperation.RECAP,
            InteractionOperation.TITLE,
        }:
            ollama_options["max_tokens"] = max_tokens

    from therapy.dialogue.dispatch import (
        active_reply_dispatch,
        reply_dispatch_scope,
    )
    from therapy.dialogue.llm_transport import llm_request_scope
    from therapy.observability.capture_policy import active_metadata_capture

    if active_metadata_capture.get() is not None:
        protected = active_reply_dispatch.get()
        if protected is None or (account_id is not None and account_id != protected.context.account_id):
            raise ProviderNotAdmitted("Provider admission denied")
    else:
        protected = await asyncio.to_thread(resolve_background_dispatch, account_id, session_id, canonical=True)
    if protected is not None:
        if os.environ.get("THERAPY_TEST_MODE") == "1":
            raise InferenceRouteUnavailable("not_admitted")
        with reply_dispatch_scope(protected), llm_request_scope(
            protected.context.account_id, "background", before_send=before_dispatch,
        ):
            return await _complete_routed(
                system, user, provider=provider, base_url=base_url, max_tokens=max_tokens,
                route=route, options=ollama_options, cache_user=cache_user,
            )

    if os.environ.get("THERAPY_TEST_MODE") == "1":
        raise InferenceRouteUnavailable("not_admitted")

    handle: AttemptHandle | None = None
    service = capture_service()
    if service is not None:
        request = InteractionRequest(
            system_instructions=system,
            messages=(Message(role="user", content=user),),
            parameters={"max_tokens": max_tokens},
        )
        provider_request: dict[str, JsonValue] = {
            "model": resolved_model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "stream": False,
            **ollama_options,
        }
        if route is not None and route.route_id:
            provider_request["route_id"] = route.route_id
        handle = await service.start_attempt(
            operation=operation,
            provider=normalize_enum(provider, Provider, Provider.UNKNOWN),
            requested_model=resolved_model,
            request=request,
            provider_request=provider_request,
            session_id=session_id,
            turn_id=turn_id,
        )

    try:
        if route is not None:
            assert account_id is not None
            with llm_request_scope(account_id, "background", before_send=before_dispatch):
                return await _complete_routed(
                    system, user, provider=provider, base_url=base_url, max_tokens=max_tokens,
                    route=route, options=ollama_options, cache_user=cache_user, handle=handle,
                )
        if provider == "anthropic":
            return await _complete_anthropic(
                system, user, resolved_model, max_tokens, handle, base_url=base_url, account_id=account_id,
                before_dispatch=before_dispatch, cache_user=cache_user,
            )
        assert base_url is not None  # both non-anthropic branches set it above
        return await _complete_openai_style(
            system, user, resolved_model, base_url, provider, handle, ollama_options, account_id=account_id,
            before_dispatch=before_dispatch,
        )
    except (asyncio.CancelledError, ProviderNotAdmitted):
        # Both cancellation and withdrawal of permission can interrupt an
        # open journal attempt before the provider gets the request.
        if handle is not None:
            await handle.abandon("cancelled")
        raise


async def _complete_routed(
    system: str, user: str, *, provider: str, base_url: str | None, max_tokens: int,
    route: LLMRoute | None, options: dict[str, JsonValue], handle: AttemptHandle | None = None,
    cache_user: bool = False,
) -> str:
    from therapy.dialogue.llm_transport import current_request_scope
    from therapy.dialogue.policy_completion import (
        ProviderRequestFailed,
        anthropic_messages_endpoint,
        check_completion_policy,
        complete_with_metadata,
        messages_with_metadata,
    )
    from therapy.observability.telemetry import emit_event

    tried: set[tuple[str, str]] = set()
    active_route = route
    try:
        while True:
            if active_route is not None and os.environ.get("THERAPY_TEST_MODE") == "1":
                raise InferenceRouteUnavailable("not_admitted")
            try:
                if provider == "anthropic":
                    endpoint = anthropic_messages_endpoint(base_url)
                    key = active_route.api_key if active_route is not None else llm_key("anthropic")
                    if active_route is not None and active_route.credential_ref is not None and not key:
                        raise InferenceRouteUnavailable("credential_unavailable")
                    check_completion_policy(endpoint, active_route, api_key=key)
                    completion = await messages_with_metadata(
                        endpoint, system, [{"role": "user", "content": user}], max_tokens=max_tokens,
                        route=active_route, api_key=key, cache_user=cache_user,
                    )
                else:
                    assert base_url is not None
                    endpoint = base_url.rstrip("/") + "/chat/completions"
                    key = active_route.api_key if active_route is not None else llm_key(provider)
                    if (active_route is not None and active_route.credential_ref is not None and not key) or (
                        provider == "openrouter" and not key
                    ):
                        raise InferenceRouteUnavailable("credential_unavailable")
                    check_completion_policy(endpoint, active_route, api_key=key)
                    headers = {"Authorization": f"Bearer {key}"} if key else None
                    completion = await complete_with_metadata(endpoint, {
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "stream": False,
                        **({"max_tokens": max_tokens} if active_route is not None else {}),
                        **options,
                    }, headers=headers, route=active_route)
                break
            except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as failure:
                scope = current_request_scope()
                if scope is None or active_route is None or not active_route.credential_pool:
                    raise
                alternate = await asyncio.to_thread(
                    retry_llm_route, scope.account_id, scope.purpose, active_route, failure, tried,
                    already_reported=True,
                )
                if alternate is None:
                    raise
                emit_event(
                    "llm.credential_failover",
                    severity=logging.WARNING,
                    component="dialogue",
                    operation=scope.purpose,
                    outcome="retry",
                    error_type=type(failure).__name__,
                    http_status=failure.status if isinstance(failure, ProviderQuotaOrAuthError) else None,
                )
                active_route = alternate
    except ProviderNotAdmitted:
        raise
    except Exception as exc:
        if handle is not None:
            status = exc.status if isinstance(exc, (ProviderQuotaOrAuthError, ProviderRequestFailed)) else None
            await handle.fail(InteractionError(status, "provider_error", None, None, 0, None))
        raise
    if handle is not None:
        await handle.succeed(InteractionResponse(
            messages=(Message(role="assistant", content=completion),), completion=completion,
        ), native_terminal={})
    return completion


async def _complete_anthropic(
    system: str,
    user: str,
    model: str,
    max_tokens: int,
    handle: AttemptHandle | None,
    *,
    base_url: str | None,
    account_id: str | None = None,
    before_dispatch: Callable[[], None] | None = None,
    cache_user: bool = False,
) -> str:
    from anthropic import DEFAULT_TIMEOUT, APIError, APITimeoutError, AsyncAnthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

    from therapy.dialogue.llm_transport import denial_from_exception
    from therapy.dialogue.policy_completion import (
        ProviderRequestFailed,
        anthropic_messages_endpoint,
    )
    from therapy.observability.telemetry import (
        instrumented_async_client,
        record_outbound_failure,
        record_outbound_retry_count,
    )

    message = None
    request_id: str | None = None
    retries_taken = 0
    request_started = clock.now()
    failure: Exception | None = None
    status: int | None = None
    timed_out = False
    ref = default_credential_ref("llm")

    try:
        async with instrumented_async_client("anthropic", timeout=DEFAULT_TIMEOUT) as client:
            key = await asyncio.to_thread(llm_key, "anthropic")
            if not key:
                raise InferenceRouteUnavailable("credential_unavailable")
            sdk = AsyncAnthropic(
                api_key=key,
                base_url=anthropic_messages_endpoint(base_url).removesuffix("/v1/messages"),
                http_client=client, max_retries=0,
            )
            for attempt in range(2):
                await asyncio.to_thread(require_credential, "llm", ref, "")
                if account_id is not None:
                    await asyncio.to_thread(require_route_current, account_id, "background", "")
                if before_dispatch is not None:
                    await asyncio.to_thread(before_dispatch)
                try:
                    request = anthropic_request_with_cache({
                        "model": model, "max_tokens": max_tokens, "system": system,
                        "messages": [{"role": "user", "content": user}],
                    }, None, cache_user=cache_user)
                    raw = await sdk.messages.with_raw_response.create(
                        **cast(MessageCreateParamsNonStreaming, request)
                    )
                    break
                except APIError as exc:
                    denial = denial_from_exception(exc)
                    if denial is None:
                        raise
                delay = denial.retry_after_s
                if attempt == 0 and denial.status == 429 and delay is not None and delay <= 5:
                    if handle is not None:
                        await handle.record_event(InteractionEventKind.RETRY, {
                            "retry_attempt": attempt, "http_status": denial.status,
                        })
                    retries_taken += 1
                    await asyncio.sleep(delay)
                    continue
                await asyncio.to_thread(report_provider_status, "llm", ref, "", denial)
                raise denial
            else:
                raise AssertionError("Completion attempt did not settle")
        request_id = raw.headers.get("request-id")
        message = raw.parse()
    except ProviderNotAdmitted:
        raise
    except (APIError, httpx.HTTPError, ProviderQuotaOrAuthError, InferenceRouteUnavailable) as exc:
        raw_status = getattr(exc, "status_code", None)
        status = exc.status if isinstance(exc, ProviderQuotaOrAuthError) else raw_status
        timed_out = isinstance(exc, (APITimeoutError, httpx.TimeoutException))
        failure = (
            ProviderQuotaOrAuthError(exc.status, retry_after_s=exc.retry_after_s)
            if isinstance(exc, ProviderQuotaOrAuthError) else
            InferenceRouteUnavailable(exc.reason) if isinstance(exc, InferenceRouteUnavailable)
            else ProviderRequestFailed(status)
        )
    except Exception as exc:
        timed_out = isinstance(exc, (APITimeoutError, httpx.TimeoutException))
        failure = exc
    finally:
        record_outbound_retry_count("anthropic", retries_taken)
    if failure is not None:
        if status is None:
            record_outbound_failure(
                "anthropic", "post", tls=True, started_at=request_started, timed_out=timed_out,
            )
        if handle is not None:
            await handle.fail(
                InteractionError(status, "http_error" if status is not None else "transport_error", None, None, 0, None),
                finish_class="provider_error" if status is not None else "transport_error",
            )
        raise failure
    assert message is not None
    parts = [getattr(block, "text", "") or "" for block in message.content]
    completion = "".join(parts).strip()
    if handle is not None:
        usage = message.usage.model_dump() if message.usage else None
        native = message.model_dump(mode="json")
        await handle.record_event(
            InteractionEventKind.PROVIDER_EVENT, {"response": native}
        )
        await handle.succeed(
            InteractionResponse(
                messages=(Message(role="assistant", content=completion),),
                completion=completion,
                finish_reason=message.stop_reason,
                usage=usage,
            ),
            native_terminal={
                "id": message.id,
                "stop_reason": message.stop_reason,
                "usage": usage,
                "request_id": request_id,
                "sdk_retries_taken": retries_taken,
            },
        )
    return completion


async def _complete_openai_style(
    system: str,
    user: str,
    model: str,
    base_url: str,
    provider: str,
    handle: AttemptHandle | None,
    ollama_options: dict[str, JsonValue],
    *,
    account_id: str | None = None,
    before_dispatch: Callable[[], None] | None = None,
) -> str:
    headers = None
    from therapy.dialogue.llm_transport import denial_from_response
    from therapy.dialogue.policy_completion import ProviderRequestFailed
    from therapy.observability.telemetry import (
        instrumented_async_client,
        record_outbound_failure,
        record_outbound_retry_count,
    )

    request_started = clock.now()
    retried_without_reasoning_effort = False
    response: httpx.Response | None = None
    failure: RuntimeError | None = None
    status: int | None = None
    provider_type = "transport_error"
    timed_out = False
    ref = default_credential_ref("llm") if provider != "ollama" else None
    try:
        key = await asyncio.to_thread(llm_key, provider)
        if provider == "openrouter" and not key:
            raise InferenceRouteUnavailable("credential_unavailable")
        if key:
            headers = {"Authorization": f"Bearer {key}"}
        async with instrumented_async_client(provider, timeout=120.0) as client:
            url = f"{base_url.rstrip('/')}/chat/completions"
            payload: dict[str, object] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                **ollama_options,
            }
            async def before_send() -> None:
                await asyncio.to_thread(require_credential, "llm", ref, "")
                if account_id is not None:
                    await asyncio.to_thread(require_route_current, account_id, "background", "")
                if before_dispatch is not None:
                    await asyncio.to_thread(before_dispatch)

            await before_send()
            if provider == "ollama":
                response, retried_without_reasoning_effort = (
                    await post_ollama_completion(client, url, payload, before_retry=before_send)
                )
            else:
                response = await client.post(url, json=chat_request_with_cache(url, payload, None), headers=headers)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        provider_type = "http_error"
        failure = denial_from_response(exc.response) or ProviderRequestFailed(status)
    except (InferenceRouteUnavailable, httpx.HTTPError) as exc:
        timed_out = isinstance(exc, httpx.TimeoutException)
        provider_type = type(exc).__name__
        failure = (
            InferenceRouteUnavailable(exc.reason) if isinstance(exc, InferenceRouteUnavailable)
            else ProviderRequestFailed()
        )
    record_outbound_retry_count(provider, int(retried_without_reasoning_effort))
    if failure is not None:
        if isinstance(failure, ProviderQuotaOrAuthError):
            await asyncio.to_thread(report_provider_status, "llm", ref, "", failure)
        if status is None:
            record_outbound_failure(
                provider, "post", tls=base_url.casefold().startswith("https://"),
                started_at=request_started, timed_out=timed_out,
            )
        if handle is not None:
            await handle.fail(
                InteractionError(status, provider_type, str(status) if status is not None else None, None, 0, None),
                finish_class="rate_limit" if status == 429 else "provider_error" if status else "transport_error",
            )
        raise failure
    assert response is not None
    body = response.json()
    content = str(body["choices"][0]["message"]["content"]).strip()
    if handle is not None:
        await handle.record_event(
            InteractionEventKind.PROVIDER_EVENT, {"response": body}
        )
        await handle.succeed(
            InteractionResponse(
                messages=(Message(role="assistant", content=content),),
                completion=content,
                finish_reason=body["choices"][0].get("finish_reason"),
                usage=body.get("usage"),
            ),
            native_terminal={
                "id": body.get("id"),
                "model": body.get("model"),
                "finish_reason": body["choices"][0].get("finish_reason"),
                "usage": body.get("usage"),
            },
        )
    return content


class LLMSummarizer:
    """LLM-backed session summarizer (anthropic | ollama | openrouter)."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._provider = provider.lower() if provider is not None else None
        self._model = model
        self._base_url = base_url

    async def summarize(self, turns: Sequence[Mapping[str, object]]) -> str:
        """Return a session summary with full user + companion context, or nothing for unheard intake."""
        eligible: list[Mapping[str, object]] = []
        has_user_content = False
        for turn in turns:
            role = str(turn.get("role") or "")
            if role not in {"user", "assistant"}:
                continue
            # Explicitly empty transcript text must not fall back to chat content.
            raw = turn.get("text", turn.get("content"))
            if not isinstance(raw, str):
                continue
            if role == "user":
                text = episode_source(raw).strip()
                if text:
                    has_user_content = True
                    eligible.append({**turn, "text": text})
            else:
                text = raw.strip()
                if text:
                    eligible.append({**turn, "text": text})
        if not has_user_content:
            return ""
        sources = render_dialogue_memory_sources(eligible)
        if not sources:
            return ""
        from therapy import extensions as core_extensions
        from therapy.knowledge.crisis import (
            CRISIS_SUMMARY_PROMPT,
            active_account_id,
            assess_conversation_arc,
            session_has_tier2_crisis,
        )

        cur_account = active_account_id()
        if core_extensions.advanced_crisis_active(cur_account):
            sid = next(
                (
                    str(turn["session_id"])
                    for turn in eligible
                    if isinstance(turn.get("session_id"), str) and turn["session_id"]
                ),
                "",
            )
            use_crisis_prompt = bool(sid and session_has_tier2_crisis(cur_account, sid))
        else:
            use_crisis_prompt = assess_conversation_arc(eligible) in {
                "heavy_crisis",
                "acute_crisis",
            }
        prompt = CRISIS_SUMMARY_PROMPT if use_crisis_prompt else SUMMARY_PROMPT
        return await complete(
            prompt,
            sources,
            provider=self._provider,
            model=self._model,
            base_url=self._base_url,
            max_tokens=summary_max_tokens(self._provider),
            operation=InteractionOperation.SUMMARY,
        )


def make_summarizer() -> Summarizer:
    """The configured summarizer (kept as a factory so alternatives can swap in)."""
    return LLMSummarizer()
