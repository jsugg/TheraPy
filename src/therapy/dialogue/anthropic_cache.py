"""Apply Anthropic's prompt-cache policy at the request boundary."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, cast

if TYPE_CHECKING:
    from therapy.extensions import LLMRoute

MAX_CACHE_BREAKPOINTS: Final = 4
_CACHEABLE_RETENTION: Final = frozenset({"standard", "zero_retention_cache_approved"})
_MID_CONVERSATION_SYSTEM_RE: Final = re.compile(
    r"(?:^|/)claude-(?:opus|sonnet|haiku)-([5-9]|\d{2,})(?:[.-]|$)"
)


def anthropic_prompt_cache_allowed(route: LLMRoute | None) -> bool:
    """Whether prompt-cache markers are allowed for this request's retention policy."""
    if os.getenv("THERAPY_ANTHROPIC_PROMPT_CACHE", "1").strip().lower() in {"0", "false", "off", "no"}:
        return False
    if route is not None:
        return route.retention_policy in _CACHEABLE_RETENTION
    from therapy.dialogue.dispatch import active_admitted_provider
    from therapy.observability.capture_policy import active_metadata_capture

    identity = active_admitted_provider.get()
    if identity is not None:
        return identity.retention_policy in _CACHEABLE_RETENTION
    env_retention = (os.getenv("THERAPY_LLM_RETENTION_POLICY") or "").strip()
    if active_metadata_capture.get() is not None:
        return env_retention in _CACHEABLE_RETENTION
    if env_retention:
        return env_retention in _CACHEABLE_RETENTION
    return True


def _supports_mid_conversation_system(
    payload: Mapping[str, object], route: LLMRoute | None,
) -> bool:
    """Mid-conversation `role: 'system'` is supported on Claude 5+ (not Claude 4.x)."""
    candidates = (
        payload.get("model"),
        route.model_revision if route is not None else None,
        route.model if route is not None else None,
    )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return _MID_CONVERSATION_SYSTEM_RE.search(candidate.strip().lower()) is not None
    return False


def _system_blocks(system: object) -> list[dict[str, object]] | None:
    if isinstance(system, str):
        return [{"type": "text", "text": system}]
    if isinstance(system, Sequence):
        blocks: list[dict[str, object]] = []
        for part in cast("Sequence[Mapping[str, object]]", system):
            text = part.get("text", part.get("content", ""))
            block: dict[str, object] = {"type": "text", "text": text}
            if "cache_control" in part:
                block["cache_control"] = part["cache_control"]
            blocks.append(block)
        return blocks
    return None


def anthropic_system_text(system: object) -> object:
    """Compare plain and structured system instructions without cache markers."""
    if isinstance(system, str):
        return system
    blocks = _system_blocks(system)
    return "\n\n".join(str(block["text"]) for block in blocks) if blocks is not None else system


def anthropic_request_with_cache(
    payload: Mapping[str, object], route: LLMRoute | None,
) -> dict[str, object]:
    allowed = anthropic_prompt_cache_allowed(route)
    existing: list[dict[str, object]] = []

    def wire_blocks(items: list[object]) -> list[object]:
        result: list[object] = []
        for item in items:
            if isinstance(item, Mapping):
                block = dict(cast("Mapping[str, object]", item))
                if "cache_control" in block:
                    existing.append(block)
                if isinstance(content := block.get("content"), list):
                    block["content"] = wire_blocks(cast("list[object]", content))
                result.append(block)
            else:
                result.append(item)
        return result

    request = dict(payload)
    if "cache_control" in request:
        existing.append(request)
    if isinstance(tools := request.get("tools"), list):
        request["tools"] = wire_blocks(cast("list[object]", tools))

    messages: list[dict[str, object]] = []
    if isinstance(raw_messages := request.get("messages"), list):
        messages = cast("list[dict[str, object]]", wire_blocks(cast("list[object]", raw_messages)))
        request["messages"] = messages

    system = request.get("system")
    blocks = _system_blocks(system)
    required: list[dict[str, object]] = []
    if allowed and blocks and blocks[0]["text"]:
        stable = blocks[0]
        required.append(stable)
        dynamic = "\n\n".join(str(block["text"]) for block in blocks[1:])
        request["system"] = [stable]
        can_use_trailing_system = not dynamic.strip() or _supports_mid_conversation_system(
            request, route,
        )
        rolling = (
            _history_tail(messages[-2])
            if os.getenv("THERAPY_ANTHROPIC_HISTORY_CACHE") == "1"
            and can_use_trailing_system
            and len(messages) >= 2 and _ends_with_user_turn(messages[-1])
            else None
        )
        if rolling is not None:
            required.append(rolling)
            if dynamic.strip():
                messages.append({"role": "system", "content": dynamic})
        elif dynamic.strip():
            request["system"] = [stable, {"type": "text", "text": dynamic}]
    elif blocks is not None:
        request["system"] = anthropic_system_text(system)

    # Reserve space for the stable prompt and history before keeping caller markers.
    remaining = MAX_CACHE_BREAKPOINTS - len(required) if allowed else 0
    for block in existing:
        if any(block is marker for marker in required):
            continue
        if remaining > 0:
            remaining -= 1
        else:
            del block["cache_control"]
    for block in required:
        if block.get("cache_control") is None:
            block["cache_control"] = {"type": "ephemeral"}
    return request


def _ends_with_user_turn(message: Mapping[str, object]) -> bool:
    if message.get("role") != "user":
        return False
    # A tool result extends the signed prefix of this reply, including its system layout.
    content = message.get("content")
    return not isinstance(content, list) or not any(
        isinstance(block, dict) and cast("dict[str, object]", block).get("type") == "tool_result"
        for block in cast("list[object]", content)
    )


def _history_tail(message: dict[str, object]) -> dict[str, object] | None:
    content = message.get("content")
    if isinstance(content, str) and content:
        blocks: list[object] = [{"type": "text", "text": content}]
    elif isinstance(content, list) and content:
        blocks = cast("list[object]", content)
    else:
        return None
    tail = blocks[-1]
    if not isinstance(tail, dict):
        return None
    block = cast("dict[str, object]", tail)
    if block.get("type") in {"thinking", "redacted_thinking"}:
        return None
    message["content"] = blocks
    return block
