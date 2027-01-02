"""One text turn in, the whole reply out — the request/response LLM boundary.

The voice pipeline answers in streaming frames (``make_llm_service``); a text
turn over HTTP needs the entire reply as a single string. This is that boundary:
the same persona (``build_system_prompt``) and the same assembled memory the
voice path uses, sent request/response to the configured provider. ``THERAPY_LLM``
selects it exactly as the streaming factory does, and ``THERAPY_TEST_MODE`` swaps
in a deterministic reply so a turn can be exercised without a provider — the same
swap the voice path makes with its deterministic LLM.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import aclosing, contextmanager
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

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
    current_request_scope,
    denial_from_response,
    open_completion_stream,
    post_completion,
    trace_reply_request,
)
from therapy.dialogue.policy import (
    build_system_prompt,
    follow_words_note,
    plain_text_reply_note,
    reply_language_reminder,
)
from therapy.dialogue.policy_completion import (
    ProviderRequestFailed,
    anthropic_messages_endpoint,
    check_completion_policy,
    complete_with_metadata,
    messages_with_metadata,
    stream_anthropic_sse_response,
    stream_complete_with_metadata,
    stream_messages_with_metadata,
    stream_openai_sse_response,
)
from therapy.dialogue.provider_cache import chat_request_with_cache, typed_system_split
from therapy.dialogue.reply_framing import AnswerFraming, answer_body
from therapy.dialogue.styles import (
    DEFAULT_CONVERSATION_STYLE,
    ConversationStyle,
    recent_reply_note,
)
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
    retry_llm_route,
)
from therapy.knowledge.context import TurnContext
from therapy.knowledge.memory_search import (
    MAX_SEARCHES,
    active_memory_search,
    after_searching,
    offering_search,
)
from therapy.memory.summarizer import LOCAL_REPLY_MAX_TOKENS
from therapy.observability.capture_policy import active_metadata_capture
from therapy.observability.telemetry import emit_event, outbound_tls_context

if TYPE_CHECKING:
    from anthropic.types import Message as AnthropicMessage

# One prior conversation turn as the chat APIs expect it: a role and its text.
Message = dict[str, str]


@contextmanager
def _typed_system(base: str, dynamic: str) -> Generator[str]:
    joined = f"{base}\n\n{dynamic}" if dynamic else base
    token = typed_system_split.set((joined, base, dynamic) if dynamic else None)
    try:
        yield joined
    finally:
        typed_system_split.reset(token)


@runtime_checkable
class TextResponder(Protocol):
    """Turn one user message, in context, into the whole assistant reply."""

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    ) -> str: ...


def system_sections(
    context: TurnContext,
    persona: str | None = None,
    *,
    language: str | None = None,
    style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    history: Sequence[Message] = (),
) -> tuple[str, str]:
    """Return `(stable_base_prompt, dynamic_turn_notes)` for typed request/response turns."""
    note = context.get("note")
    dispatch = active_reply_dispatch.get()
    base = build_system_prompt(
        persona, style=style,
        style_user_set=dispatch.context.style_user_set if dispatch else False,
        override=dispatch.override if dispatch else None,
    )
    dynamic_parts: list[str] = []
    if about_person := context.get("about_person"):
        dynamic_parts.append(about_person)
    if language is not None and (guidance := recent_reply_note(history, language)):
        dynamic_parts.append(guidance[1])
    if note:
        dynamic_parts.append(note)
    if language is not None:
        reminder = (
            follow_words_note(context["follow_words"]) if "follow_words" in context
            else reply_language_reminder(language)
        )
        dynamic_parts.append(f"{reminder}\n{plain_text_reply_note(language)}")
    return base, "\n\n".join(dynamic_parts)


def system_text(
    context: TurnContext,
    persona: str | None = None,
    *,
    language: str | None = None,
    style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    history: Sequence[Message] = (),
) -> str:
    """The persona plus this turn's assembled memory, as one system instruction.

    The voice path sends these as two system messages; the request/response
    providers take a single system string, so they are joined here. `persona`
    is the conversation's character, resolved from the session by the caller, so
    a typed turn is answered by the same character a spoken one would be;
    `style` is the account's conversation style, read the same way.
    """
    base, dynamic = system_sections(
        context, persona, language=language, style=style, history=history,
    )
    return f"{base}\n\n{dynamic}" if dynamic else base


def _conversation(history: list[Message], text: str) -> list[Message]:
    """The current conversation verbatim: prior turns then the new user message."""
    return [*history, {"role": "user", "content": text}]


class _DeterministicResponder:
    """Test-only reply that honours context signals, mirroring the voice double.

    Never used in production: the responder factory returns it only under
    ``THERAPY_TEST_MODE``. It reads the same context fields the scripted agent
    does so a test can see assembled memory reach the reply.
    """

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    ) -> str:
        resolution = context.get("resolution")
        if resolution is not None:
            return f"Thanks — I recorded that reflection as {resolution['state']}."
        insight = context.get("insight")
        if isinstance(insight, dict):
            return str(insight["reflection"])
        return "I’m with you. What feels most useful to notice here?"

    def check_policy(self) -> None:
        admit_provider(active_reply_dispatch.get(), None, metadata_only_supported=False)

    async def complete_messages(self, messages: list[Message]) -> str:
        del messages
        return "I'm with you. What feels most useful to notice here?"

    async def stream_messages(self, messages: list[Message]) -> AsyncGenerator[str]:
        yield await self.complete_messages(messages)


async def _answer_stream(deltas: AsyncGenerator[str]) -> AsyncGenerator[str]:
    framing = AnswerFraming()
    async with aclosing(deltas):
        async for delta in deltas:
            if visible := framing.feed(delta):
                yield visible
    if tail := framing.finish():
        yield tail


async def _next_pooled_route(
    route: LLMRoute | None,
    failure: ProviderQuotaOrAuthError | InferenceRouteUnavailable,
    tried: set[tuple[str, str]],
) -> LLMRoute | None:
    scope = current_request_scope()
    if scope is None or route is None or not route.credential_pool:
        return None
    alternate = await asyncio.to_thread(
        retry_llm_route, scope.account_id, scope.purpose, route, failure, tried,
        already_reported=True,
    )
    if alternate is not None:
        emit_event(
            "llm.credential_failover",
            severity=logging.WARNING,
            component="dialogue",
            operation="answer" if scope.purpose == "chat" else scope.purpose,
            outcome="retry",
            error_type=type(failure).__name__,
            http_status=failure.status if isinstance(failure, ProviderQuotaOrAuthError) else None,
        )
    return alternate


class _AnthropicResponder:
    """Claude over the Anthropic Messages API, request/response.

    Each call's client reads the process TLS context (`outbound_tls_context`):
    built per call without one, it parsed the CA bundle on main's loop (R27b).
    """

    def __init__(self, model: str, route: LLMRoute | None = None) -> None:
        self._model = model
        self._route = route
        self._endpoint = anthropic_messages_endpoint(route.base_url if route else None)

    def check_policy(self) -> None:
        check_completion_policy(
            self._endpoint, self._route,
            api_key=self._route.api_key if self._route is not None else llm_key("anthropic"),
        )

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    ) -> str:
        base, dynamic = system_sections(
            context, persona, language=language, style=style, history=history,
        )
        with _typed_system(base, dynamic) as joined:
            return await self.complete_messages([
                {"role": "system", "content": joined},
                *_conversation(history, text),
            ])

    async def complete_messages(self, messages: list[Message]) -> str:
        return answer_body(await self._complete(messages))

    async def stream_messages(self, messages: list[Message]) -> AsyncGenerator[str]:
        async with aclosing(_answer_stream(self._stream(messages))) as deltas:
            async for delta in deltas:
                yield delta

    async def _complete(self, messages: list[Message]) -> str:
        system = [message for message in messages if message["role"] == "system"]
        split = typed_system_split.get()
        if split is not None and len(system) == 1 and system[0]["content"] == split[0]:
            system = [
                {"role": "system", "content": split[1]},
                {"role": "system", "content": split[2]},
            ]
        conversation = [message for message in messages if message["role"] in ("user", "assistant")]
        route = self._route
        max_tokens = (route.max_tokens if route else None) or 1_024
        if active_metadata_capture.get() is not None or route is not None:
            tried: set[tuple[str, str]] = set()
            active_route = route
            while True:
                if active_route is not None:
                    check_completion_policy(self._endpoint, active_route, api_key=active_route.api_key)
                identity = active_admitted_provider.get()
                if identity is None:
                    raise ProviderNotAdmitted("Provider admission denied")
                try:
                    return await messages_with_metadata(
                        identity.endpoint, system, conversation, max_tokens=max_tokens, route=active_route,
                    )
                except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as denial_error:
                    alternate = await _next_pooled_route(active_route, denial_error, tried)
                    if alternate is None:
                        raise
                    active_route = alternate
        key = llm_key("anthropic")
        if not key:
            raise InferenceRouteUnavailable("credential_unavailable")
        ref = default_credential_ref("llm")
        scope = current_request_scope()
        from anthropic import APIStatusError, AsyncAnthropic, DefaultAsyncHttpxClient

        denied_route: InferenceRouteUnavailable | None = None

        async def check_before_request(_request: httpx.Request) -> None:
            nonlocal denied_route
            try:
                await asyncio.to_thread(require_credential, "llm", ref, "")
                if scope is not None:
                    await asyncio.to_thread(require_route_current, scope.account_id, scope.purpose, "")
            except InferenceRouteUnavailable as exc:
                denied_route = exc
                raise

        failure: InferenceRouteUnavailable | ProviderQuotaOrAuthError | ProviderRequestFailed | None = None
        text = ""
        async with AsyncAnthropic(
            api_key=key,
            base_url=self._endpoint.removesuffix("/v1/messages"),
            http_client=DefaultAsyncHttpxClient(
                verify=outbound_tls_context(),
                trust_env=False,
                follow_redirects=False,
                event_hooks={"request": [check_before_request, trace_reply_request]},
            ),
            max_retries=0,
        ) as client:
            try:
                request: dict[str, object] = {
                    "model": self._model,
                    "system": system,
                    "messages": conversation,
                    "max_tokens": max_tokens,
                }
                search = active_memory_search.get()
                if search is not None:
                    request = offering_search(request)
                for searches in range(1, MAX_SEARCHES + 2):
                    request = anthropic_request_with_cache(request, None)
                    message = cast("AnthropicMessage", await client.messages.create(**cast("Any", request)))
                    text = "".join(b.text for b in message.content if b.type == "text").strip()
                    follow_up = await after_searching(
                        request,
                        [b.model_dump(exclude_none=True) for b in message.content if b.type != "text"],
                        search, last=searches == MAX_SEARCHES,
                    ) if search is not None else None
                    if follow_up is None:
                        break
                    request = follow_up
            except APIStatusError as exc:
                denial = denial_from_response(exc.response)
                if denial is not None:
                    report_provider_status("llm", ref, "", denial)
                    failure = denial
                else:
                    failure = ProviderRequestFailed(exc.status_code)
            except Exception:
                if denied_route is None:
                    raise
                failure = denied_route
        if failure is not None:
            raise failure
        return text

    async def _stream(self, messages: list[Message]) -> AsyncGenerator[str]:
        system = [message for message in messages if message["role"] == "system"]
        conversation = [message for message in messages if message["role"] in ("user", "assistant")]
        route = self._route
        max_tokens = (route.max_tokens if route else None) or 1_024
        if active_metadata_capture.get() is not None or route is not None:
            tried: set[tuple[str, str]] = set()
            active_route = route
            while True:
                if active_route is not None:
                    check_completion_policy(self._endpoint, active_route, api_key=active_route.api_key)
                identity = active_admitted_provider.get()
                if identity is None:
                    raise ProviderNotAdmitted("Provider admission denied")
                yielded_any = False
                try:
                    async with aclosing(
                        stream_messages_with_metadata(
                            identity.endpoint, system, conversation, max_tokens=max_tokens, route=active_route,
                        )
                    ) as deltas:
                        async for delta in deltas:
                            yielded_any = True
                            yield delta
                    return
                except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as failure:
                    if yielded_any:
                        raise
                    alternate = await _next_pooled_route(active_route, failure, tried)
                    if alternate is None:
                        raise
                    active_route = alternate
        key = llm_key("anthropic")
        if not key:
            raise InferenceRouteUnavailable("credential_unavailable")
        thinking = os.getenv("THERAPY_LLM_THINKING_MODE", "off")
        payload: dict[str, object] = {
            "model": self._model,
            "system": system,
            "messages": conversation,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if llm_defaults.anthropic_thinking_always_on(self._model):
            payload["thinking"] = {"type": "adaptive"}
            if thinking != "adaptive":
                payload["output_config"] = {"effort": "low"}
        elif thinking == "adaptive":
            payload["thinking"] = {"type": "adaptive"}
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "accept": "text/event-stream",
        }
        try:
            payload = anthropic_request_with_cache(payload, None)
            async with open_completion_stream(self._endpoint, payload, headers, route=None) as response:
                async with aclosing(
                    stream_anthropic_sse_response(
                        response, self._endpoint, payload,
                        expected_model=self._model, route=None,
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
            raise ProviderRequestFailed(exc.response.status_code) from None
        except Exception:
            raise ProviderRequestFailed(None) from None


class _OpenAICompatibleResponder:
    """OpenRouter or Ollama over the OpenAI chat-completions surface they share.

    Each call's client reads the process TLS context (`outbound_tls_context`), as
    the Anthropic one does (R27b).
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None,
        *,
        thinking_off: bool = False,
        max_tokens: int | None = None,
        route: LLMRoute | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._thinking_off = thinking_off
        self._max_tokens = max_tokens
        self._route = route

    def check_policy(self) -> None:
        check_completion_policy(
            self._base_url.rstrip("/") + "/chat/completions", self._route,
            api_key=self._route.api_key if self._route is not None else self._api_key,
        )

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    ) -> str:
        base, dynamic = system_sections(
            context, persona, language=language, style=style, history=history,
        )
        with _typed_system(base, dynamic) as joined:
            return await self.complete_messages([
                {"role": "system", "content": joined},
                *_conversation(history, text),
            ])

    async def complete_messages(self, messages: list[Message]) -> str:
        return answer_body(await self._complete(messages))

    async def _complete(self, messages: list[Message]) -> str:
        route = self._route
        endpoint = self._base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, object] = {"model": self._model, "messages": messages}
        if self._thinking_off:
            payload["reasoning_effort"] = "none"
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        api_key = route.api_key if route is not None else self._api_key
        if route is not None and route.credential_ref is not None and not api_key:
            raise InferenceRouteUnavailable("credential_unavailable")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if active_metadata_capture.get() is not None or route is not None:
            tried: set[tuple[str, str]] = set()
            active_route = route
            while True:
                active_key = active_route.api_key if active_route is not None else self._api_key
                if active_route is not None and active_route.credential_ref is not None and not active_key:
                    raise InferenceRouteUnavailable("credential_unavailable")
                active_headers = {"Authorization": f"Bearer {active_key}"} if active_key else {}
                if active_route is not None:
                    check_completion_policy(endpoint, active_route, api_key=active_key)
                try:
                    return await complete_with_metadata(
                        endpoint, payload, headers=active_headers, route=active_route,
                    )
                except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as denial_error:
                    alternate = await _next_pooled_route(active_route, denial_error, tried)
                    if alternate is None:
                        raise
                    active_route = alternate
        failure: ProviderRequestFailed | None = None
        response: httpx.Response | None = None
        try:
            if not self._thinking_off:
                payload = chat_request_with_cache(endpoint, payload, None)
            response = await post_completion(endpoint, payload, headers, route=None, ollama_compat=self._thinking_off)
        except httpx.HTTPStatusError as exc:
            failure = ProviderRequestFailed(exc.response.status_code)
        if failure is not None:
            raise failure
        assert response is not None
        return str(response.json()["choices"][0]["message"]["content"]).strip()

    async def stream_messages(self, messages: list[Message]) -> AsyncGenerator[str]:
        async with aclosing(_answer_stream(self._stream(messages))) as deltas:
            async for delta in deltas:
                yield delta

    async def _stream(self, messages: list[Message]) -> AsyncGenerator[str]:
        route = self._route
        endpoint = self._base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, object] = {"model": self._model, "messages": messages}
        if self._thinking_off:
            payload["reasoning_effort"] = "none"
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        api_key = route.api_key if route is not None else self._api_key
        if route is not None and route.credential_ref is not None and not api_key:
            raise InferenceRouteUnavailable("credential_unavailable")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if active_metadata_capture.get() is not None or route is not None:
            tried: set[tuple[str, str]] = set()
            active_route = route
            while True:
                active_key = active_route.api_key if active_route is not None else self._api_key
                if active_route is not None and active_route.credential_ref is not None and not active_key:
                    raise InferenceRouteUnavailable("credential_unavailable")
                active_headers = {"Authorization": f"Bearer {active_key}"} if active_key else {}
                if active_route is not None:
                    check_completion_policy(endpoint, active_route, api_key=active_key)
                yielded_any = False
                try:
                    async with aclosing(
                        stream_complete_with_metadata(
                            endpoint, payload, headers=active_headers, route=active_route,
                        )
                    ) as deltas:
                        async for delta in deltas:
                            yielded_any = True
                            yield delta
                    return
                except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as failure:
                    if yielded_any:
                        raise
                    alternate = await _next_pooled_route(active_route, failure, tried)
                    if alternate is None:
                        raise
                    active_route = alternate
        stream_payload = {**payload, "stream": True}
        if not self._thinking_off:
            stream_payload = chat_request_with_cache(endpoint, stream_payload, None)
            stream_payload["stream_options"] = {"include_usage": True}
        try:
            async with open_completion_stream(
                endpoint, stream_payload, headers, route=None, ollama_compat=self._thinking_off,
            ) as response:
                async with aclosing(
                    stream_openai_sse_response(
                        response, endpoint, stream_payload,
                        identity=None, route=None, ollama_compat=self._thinking_off,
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
            raise ProviderRequestFailed(exc.response.status_code) from None
        except Exception:
            raise ProviderRequestFailed(None) from None


def make_text_responder(route: LLMRoute | None = None) -> _DeterministicResponder | _AnthropicResponder | _OpenAICompatibleResponder:
    """Select the request/response responder the way ``make_llm_service`` does.

    ``THERAPY_LLM`` chooses the provider and ``THERAPY_LLM_MODEL`` overrides the
    model; the defaults match the streaming factory so a text turn and a voice
    turn speak through the same model. Test mode short-circuits to a deterministic
    reply that needs no provider or credentials.
    """
    if os.environ.get("THERAPY_TEST_MODE") == "1":
        if route is not None:
            raise InferenceRouteUnavailable("not_admitted")
        return _DeterministicResponder()
    if route is not None:
        if route.provider == "anthropic":
            return _AnthropicResponder(route.model, route)
        if route.provider == "openrouter":
            if not route.api_key:
                raise InferenceRouteUnavailable("credential_unavailable")
            base = route.base_url or "https://openrouter.ai/api/v1"
        elif route.provider == "ollama":
            base = route.base_url or llm_defaults.ollama_direct_base_url()
        else:
            base = route.base_url or "https://api.openai.com/v1"
        return _OpenAICompatibleResponder(
            route.model, base, route.api_key,
            thinking_off=route.thinking_mode == "off" or (
                route.provider == "ollama" and route.thinking_mode == "default"
            ),
            max_tokens=route.max_tokens, route=route,
        )
    provider = os.environ.get("THERAPY_LLM", "anthropic")
    model = os.environ.get("THERAPY_LLM_MODEL")
    if provider == "anthropic":
        return _AnthropicResponder(model or llm_defaults.ANTHROPIC_MODEL)
    if provider == "openrouter":
        return _OpenAICompatibleResponder(
            model or llm_defaults.OPENROUTER_MODEL,
            "https://openrouter.ai/api/v1",
            llm_key("openrouter"),
        )
    if provider == "openai_compatible":
        return _OpenAICompatibleResponder(
            model or "gpt-4o-mini", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            llm_key("openai_compatible"),
        )
    if provider == "ollama":
        raw_budget = os.environ.get(
            "THERAPY_REPLY_MAX_TOKENS", str(LOCAL_REPLY_MAX_TOKENS)
        ).strip()
        try:
            ollama_max_tokens = int(raw_budget) if raw_budget else LOCAL_REPLY_MAX_TOKENS
        except ValueError:
            raise ValueError(
                "THERAPY_REPLY_MAX_TOKENS must be a positive integer"
            ) from None
        if ollama_max_tokens <= 0:
            raise ValueError("THERAPY_REPLY_MAX_TOKENS must be a positive integer")
        return _OpenAICompatibleResponder(
            model or llm_defaults.OLLAMA_MODEL,
            llm_defaults.ollama_direct_base_url(),
            None,
            thinking_off=True,
            max_tokens=ollama_max_tokens,
        )
    raise ValueError(f"Unknown THERAPY_LLM provider: {provider!r}")


async def complete_policy_reply(
    messages: Callable[[], list[Message]], route: LLMRoute | None = None,
) -> str:
    responder = make_text_responder() if route is None else make_text_responder(route)
    if route is None:
        responder.check_policy()
    return await responder.complete_messages(messages())


async def stream_policy_reply(
    messages: Callable[[], list[Message]], route: LLMRoute | None = None,
) -> AsyncGenerator[str]:
    responder = make_text_responder() if route is None else make_text_responder(route)
    if route is None:
        responder.check_policy()
    async with aclosing(responder.stream_messages(messages())) as deltas:
        async for delta in deltas:
            yield delta


__all__ = [
    "Message",
    "TextResponder",
    "complete_policy_reply",
    "make_text_responder",
    "stream_policy_reply",
    "system_text",
]
