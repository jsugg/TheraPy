"""Session-summary distillation, provider-swappable.

Only transcript text reaches the LLM — raw audio never leaves the data
directory. Provider selection mirrors the pipeline's `THERAPY_LLM`
convention (the Pipecat pipeline), but this module stays framework-free: the
SDK or plain HTTP, no pipeline services. Summarization runs once, at session
end, off the realtime path.
"""

import asyncio
import os
from collections.abc import Mapping, Sequence
from typing import Protocol

import httpx

from therapy import llm_defaults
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

SUMMARY_PROMPT = """Distill the session transcript into a compact English summary.
Write plain prose for a future conversation to rely on, using at most about
eight sentences. Capture the topics discussed, the user's emotional state,
distinctive personal facts the user shared (keep names and specifics verbatim),
and any commitments or open threads. Phrase claims as remembered context, e.g.
"The user said..." Do not add advice, diagnoses, or facts not present in the
transcript."""

#: What the summary above is allowed to cost, in tokens.
#:
#: Everything here queues behind one model server, so how long a write-up runs
#: is how long the machine is gone — and the app leaves it alone for only thirty
#: seconds after a conversation ends before starting one. Uncapped, this
#: inherited the generic five-hundred-token budget and was measured at 46.4 s,
#: long enough to still be holding the machine when the owner opened their next
#: conversation and to fail the connect they were waiting on.
#:
#: Sized at what the prompt already asks for — about eight sentences — rather
#: than at what the settle can absorb, because a summary nobody reads to the end
#: is not worth a second of somebody's evening either way.
SUMMARY_MAX_TOKENS = 200
# Ollama replies and summaries; typed and voice replies measured well under it.
LOCAL_REPLY_MAX_TOKENS = 512


TITLE_PROMPT = """Give this session a very short title: three to six words naming its
main topic. Write the title in {language}. Output only the title itself —
no quotes, no colon or subtitle, no trailing punctuation, no explanation.
Keep it within 48 characters."""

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
    stripped = raw.strip()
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


async def entitle(turns: Sequence[Mapping[str, object]]) -> str | None:
    """A short topic title in the session's dominant language.

    **The titler never sees an assistant turn.** A session was observed titled
    "Claro. Aquí soy yo, lista para ayudarte…" — the companion clearing its
    throat, promoted to the name of someone's conversation. Filtering here
    rather than prompting against it makes that outcome unreachable instead of
    unlikely: titles exist to help a person find their own thoughts again, so
    only their own words are eligible input.
    """
    spoken = user_turns(turns)
    if len(spoken) < TITLE_UPGRADE_MIN_USER_TURNS:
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
        return await _dispatch(
            system,
            user,
            provider=provider,
            model=model,
            base_url=base_url,
            max_tokens=max_tokens,
            operation=operation,
            session_id=session_id,
            turn_id=turn_id,
            account_id=account_id,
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
) -> str:
    """Resolve the provider, open the journal attempt, and make the call."""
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
    else:
        raise ValueError(f"Unknown THERAPY_LLM provider: {provider!r}")

    if provider == "ollama" and max_tokens <= 0:
        raise ValueError("Ollama max_tokens must be a positive integer")

    ollama_options: dict[str, JsonValue] = {}
    if provider == "ollama":
        ollama_options["reasoning_effort"] = "none"
        if operation in {
            InteractionOperation.SUMMARY,
            InteractionOperation.JUDGE,
            InteractionOperation.RECAP,
            InteractionOperation.TITLE,
        }:
            ollama_options["max_tokens"] = max_tokens

    from therapy.dialogue.dispatch import (
        ProviderNotAdmitted,
        active_reply_dispatch,
        reply_dispatch_scope,
        resolve_background_dispatch,
    )
    from therapy.dialogue.policy_completion import (
        anthropic_messages_endpoint,
        check_completion_policy,
        complete_with_metadata,
        messages_with_metadata,
    )
    from therapy.observability.capture_policy import active_metadata_capture

    if active_metadata_capture.get() is not None:
        protected = active_reply_dispatch.get()
        if protected is None:
            raise ProviderNotAdmitted("Provider admission denied")
    else:
        protected = resolve_background_dispatch(account_id, session_id)
    if protected is not None:
        with reply_dispatch_scope(protected):
            if provider == "anthropic":
                endpoint = anthropic_messages_endpoint(base_url)
                check_completion_policy(endpoint)
                return await messages_with_metadata(
                    endpoint, system, [{"role": "user", "content": user}], max_tokens=max_tokens,
                )
            if provider not in ("ollama", "openrouter") or not base_url:
                raise ProviderNotAdmitted("Provider capture policy is unsupported")
            endpoint = base_url.rstrip("/") + "/chat/completions"
            check_completion_policy(endpoint)
            headers = (
                {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
                if provider == "openrouter" else None
            )
            return await complete_with_metadata(endpoint, {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                **ollama_options,
            }, headers=headers)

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
        if provider == "anthropic":
            return await _complete_anthropic(
                system, user, resolved_model, max_tokens, handle
            )
        assert base_url is not None  # both non-anthropic branches set it above
        return await _complete_openai_style(
            system, user, resolved_model, base_url, provider, handle, ollama_options
        )
    except asyncio.CancelledError:
        # The finalizer gives housekeeping up part-way when the owner starts
        # waiting. CancelledError skips both providers' `except Exception`
        # closers, and an attempt with no terminal reads as a call in flight forever.
        if handle is not None:
            await handle.abandon("cancelled")
        raise


async def _complete_anthropic(
    system: str,
    user: str,
    model: str,
    max_tokens: int,
    handle: AttemptHandle | None,
) -> str:
    from anthropic import (
        DEFAULT_MAX_RETRIES,
        DEFAULT_TIMEOUT,
        APIError,
        APITimeoutError,
        AsyncAnthropic,
    )

    from therapy.observability.telemetry import (
        instrumented_async_client,
        record_outbound_failure,
        record_outbound_retry_count,
    )

    request_id: str | None = None
    retries_taken = 0
    request_attempts = 0
    request_started = clock.now()

    async def _count_request(_request: httpx.Request) -> None:
        nonlocal request_attempts
        request_attempts += 1

    async def _capture_retry(response: httpx.Response) -> None:
        if (
            handle is None
            or not (
                response.status_code in {408, 409, 429} or response.status_code >= 500
            )
            or request_attempts > DEFAULT_MAX_RETRIES
        ):
            return
        await response.aread()
        await handle.record_event(
            InteractionEventKind.RETRY,
            {
                "retry_attempt": max(0, request_attempts - 1),
                "http_status": response.status_code,
                "provider_error_body": response.text,
            },
        )

    try:
        async with instrumented_async_client(
            "anthropic", timeout=DEFAULT_TIMEOUT
        ) as client:
            client.event_hooks["request"].append(_count_request)
            client.event_hooks["response"].append(_capture_retry)
            # Only the allowlisted request ID and retry count leave the raw
            # response wrapper; provider headers never reach either plane.
            raw = await AsyncAnthropic(
                http_client=client,
                max_retries=DEFAULT_MAX_RETRIES,
            ).messages.with_raw_response.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        request_id = raw.headers.get("request-id")
        retries_taken = int(getattr(raw, "retries_taken", 0) or 0)
        message = raw.parse()
    except APIError as exc:
        if getattr(exc, "status_code", None) is None:
            record_outbound_failure(
                "anthropic",
                "post",
                tls=True,
                started_at=request_started,
                timed_out=isinstance(exc, APITimeoutError),
            )
        if handle is not None:
            await handle.fail(
                InteractionError(
                    http_status=getattr(exc, "status_code", None),
                    provider_type=getattr(exc, "type", None) or type(exc).__name__,
                    provider_code=None,
                    provider_error_body=getattr(exc, "body", None) and str(exc.body),
                    retry_attempt=0,
                    provider_request_id=getattr(exc, "request_id", None),
                )
            )
        raise
    except Exception as exc:
        record_outbound_failure(
            "anthropic",
            "post",
            tls=True,
            started_at=request_started,
            timed_out=isinstance(exc, httpx.TimeoutException),
        )
        if handle is not None:
            await handle.fail(
                InteractionError(
                    http_status=None,
                    provider_type=type(exc).__name__,
                    provider_code=None,
                    provider_error_body=None,
                    retry_attempt=0,
                    provider_request_id=None,
                ),
                finish_class="transport_error",
            )
        raise
    finally:
        record_outbound_retry_count(
            "anthropic", max(retries_taken, request_attempts - 1)
        )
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
) -> str:
    headers = None
    if provider == "openrouter":
        headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    from therapy.observability.telemetry import (
        instrumented_async_client,
        record_outbound_failure,
        record_outbound_retry_count,
    )

    request_started = clock.now()
    retried_without_reasoning_effort = False
    try:
        async with instrumented_async_client(provider, timeout=120.0) as client:
            url = f"{base_url.rstrip('/')}/chat/completions"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                **ollama_options,
            }
            if provider == "ollama":
                response, retried_without_reasoning_effort = (
                    await post_ollama_completion(client, url, payload)
                )
            else:
                response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        record_outbound_retry_count(provider, int(retried_without_reasoning_effort))
        if handle is not None:
            await handle.fail(
                InteractionError(
                    http_status=exc.response.status_code,
                    provider_type="http_error",
                    provider_code=str(exc.response.status_code),
                    provider_error_body=exc.response.text[:100_000],
                    retry_attempt=0,
                    provider_request_id=None,
                ),
                finish_class=(
                    "rate_limit"
                    if exc.response.status_code == 429
                    else "provider_error"
                ),
            )
        raise
    except httpx.HTTPError as exc:
        record_outbound_retry_count(provider, int(retried_without_reasoning_effort))
        record_outbound_failure(
            provider,
            "post",
            tls=base_url.casefold().startswith("https://"),
            started_at=request_started,
            timed_out=isinstance(exc, httpx.TimeoutException),
        )
        if handle is not None:
            await handle.fail(
                InteractionError(
                    http_status=None,
                    provider_type=type(exc).__name__,
                    provider_code=None,
                    provider_error_body=None,
                    retry_attempt=0,
                    provider_request_id=None,
                ),
                finish_class="transport_error",
            )
        raise
    record_outbound_retry_count(provider, int(retried_without_reasoning_effort))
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
        self._provider = (
            provider or os.environ.get("THERAPY_LLM", "anthropic")
        ).lower()
        self._model = model
        self._base_url = base_url

    async def summarize(self, turns: Sequence[Mapping[str, object]]) -> str:
        """Return a compact session summary; empty string for no turns."""
        if not turns:
            return ""
        return await complete(
            SUMMARY_PROMPT,
            render_transcript(turns),
            provider=self._provider,
            model=self._model,
            base_url=self._base_url,
            max_tokens=SUMMARY_MAX_TOKENS,
            operation=InteractionOperation.SUMMARY,
        )


def make_summarizer() -> Summarizer:
    """The configured summarizer (kept as a factory so alternatives can swap in)."""
    return LLMSummarizer()
