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

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from therapy import llm_defaults
from therapy.dialogue.dispatch import (
    ProviderNotAdmitted,
    active_admitted_provider,
    active_reply_dispatch,
    admit_provider,
)
from therapy.dialogue.policy import (
    build_system_prompt,
    plain_text_reply_note,
    reply_language_reminder,
)
from therapy.dialogue.policy_completion import (
    anthropic_messages_endpoint,
    check_completion_policy,
    complete_with_metadata,
    messages_with_metadata,
)
from therapy.dialogue.styles import DEFAULT_CONVERSATION_STYLE, ConversationStyle
from therapy.knowledge.context import TurnContext
from therapy.llm_compat import post_ollama_completion
from therapy.memory.summarizer import LOCAL_REPLY_MAX_TOKENS
from therapy.observability.capture_policy import active_metadata_capture
from therapy.observability.telemetry import outbound_tls_context

if TYPE_CHECKING:
    from anthropic.types import MessageParam

# One prior conversation turn as the chat APIs expect it: a role and its text.
Message = dict[str, str]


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


def system_text(
    context: TurnContext,
    persona: str | None = None,
    *,
    language: str | None = None,
    style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
) -> str:
    """The persona plus this turn's assembled memory, as one system instruction.

    The voice path sends these as two system messages; the request/response
    providers take a single system string, so they are joined here. `persona`
    is the conversation's character, resolved from the session by the caller, so
    a typed turn is answered by the same character a spoken one would be;
    `style` is the account's conversation style, read the same way.
    """
    note = context.get("note")
    dispatch = active_reply_dispatch.get()
    prompt = build_system_prompt(
        persona, style=style,
        style_user_set=dispatch.context.style_user_set if dispatch else False,
        override=dispatch.override if dispatch else None,
    )
    if note:
        prompt = f"{prompt}\n\n{note}"
    if language is not None:
        prompt = (
            f"{prompt}\n\n{reply_language_reminder(language)}\n"
            f"{plain_text_reply_note(language)}"
        )
    return prompt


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


class _AnthropicResponder:
    """Claude over the Anthropic Messages API, request/response.

    Each call's client reads the process TLS context (`outbound_tls_context`):
    built per call without one, it parsed the CA bundle on main's loop (R27b).
    """

    def __init__(self, model: str) -> None:
        self._model = model

    def check_policy(self) -> None:
        check_completion_policy(anthropic_messages_endpoint())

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
        return await self.complete_messages([
            {"role": "system", "content": system_text(context, persona, language=language, style=style)},
            *_conversation(history, text),
        ])

    async def complete_messages(self, messages: list[Message]) -> str:
        system = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
        conversation = [message for message in messages if message["role"] in ("user", "assistant")]
        if active_metadata_capture.get() is not None:
            identity = active_admitted_provider.get()
            if identity is None:
                raise ProviderNotAdmitted("Provider admission denied")
            return await messages_with_metadata(identity.endpoint, system, conversation, max_tokens=1_024)

        from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

        # The SDK's own client defaults (timeouts, limits, keep-alive), over the
        # shared context; closed with the call, as its own client never was.
        async with AsyncAnthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            http_client=DefaultAsyncHttpxClient(verify=outbound_tls_context()),
        ) as client:
            message = await client.messages.create(
                model=self._model,
                system=system,
                messages=cast("list[MessageParam]", conversation),
                max_tokens=1_024,
            )
        return "".join(
            block.text for block in message.content if block.type == "text"
        ).strip()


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
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._thinking_off = thinking_off
        self._max_tokens = max_tokens

    def check_policy(self) -> None:
        check_completion_policy(self._base_url.rstrip("/") + "/chat/completions")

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
        return await self.complete_messages([
            {
                "role": "system",
                "content": system_text(context, persona, language=language, style=style),
            },
            *_conversation(history, text),
        ])

    async def complete_messages(self, messages: list[Message]) -> str:
        import httpx

        metadata = active_metadata_capture.get()
        payload: dict[str, object] = {"model": self._model, "messages": messages}
        if self._thinking_off:
            payload["reasoning_effort"] = "none"
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        if metadata is not None:
            return await complete_with_metadata(
                self._base_url.rstrip("/") + "/chat/completions", payload, headers=headers,
            )
        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=60, verify=outbound_tls_context()
        ) as http:
            if self._thinking_off:
                response, _ = await post_ollama_completion(
                    http, "/chat/completions", payload
                )
            else:
                response = await http.post(
                    "/chat/completions",
                    json=payload,
                    headers=headers,
                )
            response.raise_for_status()
            data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()


def make_text_responder() -> _DeterministicResponder | _AnthropicResponder | _OpenAICompatibleResponder:
    """Select the request/response responder the way ``make_llm_service`` does.

    ``THERAPY_LLM`` chooses the provider and ``THERAPY_LLM_MODEL`` overrides the
    model; the defaults match the streaming factory so a text turn and a voice
    turn speak through the same model. Test mode short-circuits to a deterministic
    reply that needs no provider or credentials.
    """
    if os.environ.get("THERAPY_TEST_MODE") == "1":
        return _DeterministicResponder()
    provider = os.environ.get("THERAPY_LLM", "anthropic")
    model = os.environ.get("THERAPY_LLM_MODEL")
    if provider == "anthropic":
        return _AnthropicResponder(model or llm_defaults.ANTHROPIC_MODEL)
    if provider == "openrouter":
        return _OpenAICompatibleResponder(
            model or llm_defaults.OPENROUTER_MODEL,
            "https://openrouter.ai/api/v1",
            os.environ["OPENROUTER_API_KEY"],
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


async def complete_policy_reply(messages: Callable[[], list[Message]]) -> str:
    responder = make_text_responder()
    responder.check_policy()
    return await responder.complete_messages(messages())


__all__ = ["Message", "TextResponder", "make_text_responder", "system_text"]
