"""Provider-specific prompt caching for Chat Completions requests."""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

from therapy.dialogue.anthropic_cache import (
    anthropic_history_cache_supported,
    prompt_cache_allowed,
)

if TYPE_CHECKING:
    from therapy.extensions import LLMRoute

# Keep the joined prompt at the responder boundary until the actual route and model are known.
typed_system_split: ContextVar[tuple[str, str, str] | None] = ContextVar("typed_system_split", default=None)


def chat_request_with_cache(
    endpoint: str, payload: dict[str, object], route: LLMRoute | None,
) -> dict[str, object]:
    if route is not None and route.provider not in {"openai_compatible", "openrouter"}:
        return payload
    host = urlsplit(endpoint).hostname or ""
    model = str(payload.get("model") or "")
    openai = host == "api.openai.com"
    if openai:
        if route is not None and route.provider != "openai_compatible":
            return payload
        if not prompt_cache_allowed(route, "openai"):
            return payload
    elif not (
        (host == "openrouter.ai" or host.endswith(".openrouter.ai"))
        and model.startswith("anthropic/")
        and prompt_cache_allowed(route, "openrouter")
    ):
        return payload

    messages = cast("list[dict[str, object]]", payload.get("messages"))
    if not messages or messages[0].get("role") != "system":
        return payload
    prefix = messages[0].get("content")
    if not isinstance(prefix, str) or not prefix.strip():
        return payload

    history = not openai and anthropic_history_cache_supported(model)
    wire = list(messages)
    split = typed_system_split.get()
    dynamic = ""
    if split is not None and prefix == split[0]:
        _, prefix, dynamic = split
    elif history and wire[-1].get("role") == "user":
        # Voice context can insert current-turn notes just before the user.
        notes: list[str] = []
        while len(wire) >= 3 and wire[-2].get("role") == "system":
            note = wire[-2].get("content")
            if not isinstance(note, str):
                break
            notes.append(note)
            wire.pop(-2)
        dynamic = "\n\n".join(reversed(notes))

    if dynamic and (openai or history):
        from therapy.knowledge.context import split_recent_conversations_block

        recent, dynamic = split_recent_conversations_block(dynamic)
        if recent:
            prefix += "\n\n" + recent

    if openai:
        key = hashlib.sha256(f"{model}\0{prefix}".encode()).hexdigest()[:24]
        payload = {**payload, "prompt_cache_key": f"therapy:{key}"}
        wire[0] = {**messages[0], "content": prefix}
    else:
        def marked(text: str) -> dict[str, object]:
            return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}

        blocks = [marked(prefix)]
        if dynamic and not history:
            blocks.append({"type": "text", "text": dynamic})
            dynamic = ""
        wire[0] = {**messages[0], "content": blocks}
        if history and len(wire) >= 3 and wire[-1].get("role") == "user":
            prior = wire[-2]
            text = prior.get("content")
            if prior.get("role") in {"user", "assistant"} and isinstance(text, str) and text.strip():
                wire[-2] = {**prior, "content": [marked(text)]}
    if dynamic:
        from therapy.perception.ser_adapter import align_context_lines_for_trailing_note

        wire.append({"role": "system", "content": align_context_lines_for_trailing_note(dynamic)})
    return {**payload, "messages": wire}
