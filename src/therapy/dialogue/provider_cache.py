"""Provider-specific prompt caching for Chat Completions requests."""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal, cast
from urllib.parse import urlsplit

from therapy.dialogue.anthropic_cache import (
    anthropic_history_cache_supported,
    prompt_cache_allowed,
)

if TYPE_CHECKING:
    from therapy.extensions import LLMRoute

# Keep the joined prompt at the responder boundary until the actual route and model are known.
typed_system_split: ContextVar[tuple[str, str, str] | None] = ContextVar("typed_system_split", default=None)


def chat_cache_provider(
    endpoint: str, model: str, route: LLMRoute | None,
) -> Literal["openai", "openrouter"] | None:
    if route is not None and route.provider not in {"openai_compatible", "openrouter"}:
        return None
    host = urlsplit(endpoint).hostname or ""
    if (
        host == "api.openai.com"
        and (route is None or route.provider == "openai_compatible")
        and prompt_cache_allowed(route, "openai")
    ):
        return "openai"
    if (
        (host == "openrouter.ai" or host.endswith(".openrouter.ai"))
        and model.startswith("anthropic/")
        and prompt_cache_allowed(route, "openrouter")
    ):
        return "openrouter"
    return None


def chat_request_with_cache(
    endpoint: str, payload: dict[str, object], route: LLMRoute | None,
) -> dict[str, object]:
    model = str(payload.get("model") or "")
    provider = chat_cache_provider(endpoint, model, route)
    if provider is None:
        return payload

    messages = cast("list[dict[str, object]]", payload.get("messages"))
    if not messages or messages[0].get("role") != "system":
        return payload
    prefix = messages[0].get("content")
    if not isinstance(prefix, str) or not prefix.strip():
        return payload

    wire = list(messages)
    notes: list[str] = []
    split = typed_system_split.get()
    if split is not None and prefix == split[0]:
        _, prefix, dynamic = split
        notes.append(dynamic)
    while len(wire) > 1 and wire[1].get("role") == "system":
        note = wire[1].get("content")
        if not isinstance(note, str):
            break
        notes.append(note)
        wire.pop(1)
    dynamic = "\n\n".join(notes)
    history = provider == "openrouter" and anthropic_history_cache_supported(model)
    if dynamic and (provider == "openai" or history):
        from therapy.knowledge.context import split_recent_conversations_block

        recent, dynamic = split_recent_conversations_block(dynamic)
        if recent:
            prefix += "\n\n" + recent

    if provider == "openai":
        key = hashlib.sha256(f"{model}\0{prefix}".encode()).hexdigest()[:24]
        payload = {**payload, "prompt_cache_key": f"therapy:{key}"}
        wire[0] = {**messages[0], "content": prefix}
        if dynamic:
            index = len(wire) - 1 if wire[-1].get("role") == "user" else len(wire)
            wire.insert(index, {"role": "system", "content": dynamic})
    else:
        def marked(text: str) -> dict[str, object]:
            return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}

        blocks = [marked(prefix)]
        if dynamic:
            blocks.append({"type": "text", "text": dynamic})
        wire[0] = {**messages[0], "content": blocks}
        if history and not dynamic and len(wire) >= 3 and wire[-1].get("role") == "user":
            prior = wire[-2]
            text = prior.get("content")
            if prior.get("role") in {"user", "assistant"} and isinstance(text, str) and text.strip():
                wire[-2] = {**prior, "content": [marked(text)]}
    return {**payload, "messages": wire}
