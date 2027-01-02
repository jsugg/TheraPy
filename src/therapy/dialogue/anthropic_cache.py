"""Apply Anthropic's prompt-cache policy at the request boundary."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal, cast

if TYPE_CHECKING:
    from therapy.extensions import LLMRoute

MAX_CACHE_BREAKPOINTS: Final = 4
_CACHEABLE_RETENTION: Final = frozenset({"standard", "zero_retention_cache_approved"})
# Official Messages API mid-conversation `role: "system"` support:
# https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
# Supported: Opus 4.8+, Opus 5+, Sonnet 5.5+, Haiku 5.5+, Fable 5+, Mythos 5+
# (explicitly excludes Sonnet 5 / 5.0, Haiku 5 / 5.0, and Opus <= 4.7).
_CLAUDE_FAMILY_VERSION_RE: Final = re.compile(
    r"(?:^|[/.])claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:[.-](\d{1,2})(?=$|[-.@:]))?(?=$|[-.@:])"
)
_MID_CONVERSATION_SYSTEM_MIN_VERSION: Final[dict[str, tuple[int, int]]] = {
    "opus": (4, 8),
    "sonnet": (5, 5),
    "haiku": (5, 5),
    "fable": (5, 0),
    "mythos": (5, 0),
}


def _model_supports_mid_conversation_system(model: str) -> bool:
    match = _CLAUDE_FAMILY_VERSION_RE.search(model.strip().lower())
    if match is None:
        return False
    family = match.group(1)
    major = int(match.group(2))
    minor = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor) >= _MID_CONVERSATION_SYSTEM_MIN_VERSION[family]


def anthropic_history_cache_enabled() -> bool:
    return os.getenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1").strip().lower() not in {"0", "false", "off", "no"}


def anthropic_history_cache_supported(model: str) -> bool:
    return anthropic_history_cache_enabled() and _model_supports_mid_conversation_system(model)


def anthropic_prompt_cache_allowed(route: LLMRoute | None) -> bool:
    return prompt_cache_allowed(route, "anthropic")


def prompt_cache_allowed(route: LLMRoute | None, provider: Literal["anthropic", "openrouter", "openai"]) -> bool:
    """OpenRouter Claude shares the Anthropic switch but requires explicit cacheable retention."""
    switch = "THERAPY_OPENAI_PROMPT_CACHE" if provider == "openai" else "THERAPY_ANTHROPIC_PROMPT_CACHE"
    if os.getenv(switch, "1").strip().lower() in {"0", "false", "off", "no"}:
        return False
    if route is not None:
        return route.retention_policy in _CACHEABLE_RETENTION
    from therapy.dialogue.dispatch import active_admitted_provider
    from therapy.observability.capture_policy import active_metadata_capture

    identity = active_admitted_provider.get()
    private = active_metadata_capture.get() is not None
    if identity is not None and (identity.retention_policy is not None or private or provider != "openai"):
        return identity.retention_policy in _CACHEABLE_RETENTION
    env_retention = (os.getenv("THERAPY_LLM_RETENTION_POLICY") or "").strip()
    if private or env_retention:
        return env_retention in _CACHEABLE_RETENTION
    return provider != "openrouter"


def _supports_mid_conversation_system(
    payload: Mapping[str, object], route: LLMRoute | None,
) -> bool:
    """Whether the target Claude model supports mid-conversation `role: 'system'`."""
    from therapy.dialogue.dispatch import active_admitted_provider

    identity = active_admitted_provider.get()
    candidates = (
        payload.get("model"),
        route.model_revision if route is not None else None,
        route.model if route is not None else None,
        identity.resolved_model_revision if identity is not None else None,
    )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return _model_supports_mid_conversation_system(candidate)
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
    payload: Mapping[str, object], route: LLMRoute | None, *,
    cache_user: bool = False, preserve_system: bool = False,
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
        from therapy.knowledge.context import (
            RECENT_MARKER,
            has_recent_clock_line,
            split_recent_conversations_block,
        )
        from therapy.perception.ser_adapter import align_context_lines_for_trailing_note

        stable = blocks[0]
        required.append(stable)
        dynamic = "\n\n".join(str(block["text"]) for block in blocks[1:])
        request["system"] = [stable]
        history_cache = anthropic_history_cache_enabled()
        ends_with_user = bool(messages) and _ends_with_user_turn(messages[-1])
        stable_recent, volatile_dynamic = (
            split_recent_conversations_block(dynamic) if history_cache and dynamic.strip() else (None, dynamic)
        )
        can_use_trailing_system = not volatile_dynamic.strip() or _supports_mid_conversation_system(
            request, route,
        )
        rolling = (
            _history_tail(messages[-2])
            if history_cache
            and can_use_trailing_system
            and len(messages) >= 2 and ends_with_user
            else None
        )
        # Preserve an already-cached `RECENT_MARKER` block in `system[1]` across tool follow-ups
        # (where `_ends_with_user_turn` is False) and repeated calls.
        already_cached_recent = (
            history_cache
            and len(blocks) == 2
            and str(blocks[1]["text"]).startswith(RECENT_MARKER)
            and blocks[1].get("cache_control") is not None
            and not has_recent_clock_line(str(blocks[1]["text"]))
        )
        if preserve_system and rolling is not None and volatile_dynamic.strip():
            # Moving an unchanged leading note would invalidate the previous signed reply.
            request["system"] = [stable, {"type": "text", "text": dynamic}]
            required.append(rolling)
        elif history_cache and stable_recent is not None and can_use_trailing_system and ends_with_user:
            recent_block: dict[str, object] = {"type": "text", "text": stable_recent}
            request["system"] = [stable, recent_block]
            required.append(recent_block)
            if rolling is not None:
                required.append(rolling)
            if volatile_dynamic.strip():
                messages.append({
                    "role": "system",
                    "content": align_context_lines_for_trailing_note(volatile_dynamic),
                })
        elif rolling is not None:
            required.append(rolling)
            if dynamic.strip():
                messages.append({
                    "role": "system",
                    "content": align_context_lines_for_trailing_note(dynamic),
                })
        elif already_cached_recent:
            request["system"] = [stable, blocks[1]]
            required.append(blocks[1])
        elif dynamic.strip():
            request["system"] = [stable, {"type": "text", "text": dynamic}]
    elif blocks is not None:
        request["system"] = anthropic_system_text(system)

    if allowed and cache_user and len(messages) == 1 and _ends_with_user_turn(messages[0]):
        if (user := _history_tail(messages[0])) is not None:
            required.append(user)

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
    if isinstance(content, str):
        if not content.strip():
            return None
        blocks: list[object] = [{"type": "text", "text": content}]
    elif isinstance(content, list) and content:
        blocks = cast("list[object]", content)
    else:
        return None
    for candidate in reversed(blocks):
        if not isinstance(candidate, dict):
            continue
        block = cast("dict[str, object]", candidate)
        block_type = block.get("type")
        if block_type in {"thinking", "redacted_thinking"}:
            continue
        if block_type == "text" and not str(block.get("text") or "").strip():
            continue
        message["content"] = blocks
        return block
    return None
