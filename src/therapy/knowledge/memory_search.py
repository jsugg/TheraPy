"""A read-only search of earlier conversations that the model may run while it replies."""

import json
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, cast


@dataclass(frozen=True, slots=True)
class MemorySearch:
    run: Callable[[Mapping[str, object]], Awaitable[str]]
    #: Said when a reply that has already begun cannot go on after its search.
    apology: str = ""
    #: Called as a follow-up request opens, whose first word has to be waited for again.
    restart_wait: Callable[[], None] = lambda: None


#: Set around a typed reply that may search. Voice services are handed theirs.
active_memory_search: ContextVar[MemorySearch | None] = ContextVar(
    "therapy_active_memory_search", default=None
)

#: Searches one reply may run before the tool is withdrawn and the model has to answer.
MAX_SEARCHES: Final = 2
#: Searches one request may ask for at once.
MAX_PARALLEL: Final = 2
#: A model that is about to search may first write itself a note, such as "Nothing here, must
#: search". A reply's opening is held for this many characters, less than half a second, so that
#: a note can be dropped before it is spoken. Longer openings are part of the answer.
OPENING_CHARS: Final = 120
UNAVAILABLE: Final = "The search is unavailable right now. Say so instead of guessing."

SEARCH_TOOL: Final[dict[str, object]] = {
    "name": "search_past_conversations",
    "description": (
        "Search this user's earlier conversations with you — across BOTH what the user said and "
        "what YOU (the companion) said — by subject, date, or both. Returns the session_id, date, "
        "summary, and matching excerpts from either speaker. You can also pass `session_id` (and "
        "optional `around_turn_id`) to read a bounded verbatim excerpt around a specific moment in "
        "a past conversation (for example when the user asks to hear an exact phrase you said). "
        "Use it when the user refers to something from an earlier conversation not already in your "
        "context. Do not use it for anything else. Search before you say nothing fits or ask for a "
        "clue. Never guess when nothing is found. Everything you write is said to the user, so when "
        "you search, call this first and write nothing before it, about it, or about your context."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Words or concepts to look for across both user and companion turns. "
                    "Summaries are in English and turns are in the spoken language, so include both when they differ."
                ),
            },
            "from_date": {"type": "string", "description": "First local day, YYYY-MM-DD."},
            "to_date": {"type": "string", "description": "Last local day, YYYY-MM-DD."},
            "session_id": {
                "type": "string",
                "description": "Optional past session_id from a previous search result to read a bounded verbatim excerpt.",
            },
            "around_turn_id": {
                "type": "integer",
                "description": "Optional turn_id inside `session_id` to center the bounded excerpt around.",
            },
        },
    },
}


@contextmanager
def searching_memory(search: MemorySearch | None) -> Generator[None]:
    token = active_memory_search.set(search)
    try:
        yield
    finally:
        active_memory_search.reset(token)


def offering_search(params: Mapping[str, object]) -> dict[str, object]:
    return {**params, "tools": [SEARCH_TOOL]}


async def after_searching(
    params: Mapping[str, object],
    content: Sequence[Mapping[str, object]],
    search: MemorySearch,
    *,
    last: bool,
) -> dict[str, object] | None:
    """The follow-up request that answers `content`'s searches, or None when it has none.

    Text the user was not given has to be left out of `content`, or it would never be repeated."""
    calls = [block for block in content if block.get("type") == "tool_use"]
    if not calls:
        return None
    results: list[dict[str, object]] = []
    for index, call in enumerate(calls):
        arguments = call.get("input")
        try:
            found = await search.run(
                cast("Mapping[str, object]", arguments) if isinstance(arguments, dict) else {}
            ) if index < MAX_PARALLEL else f"Only {MAX_PARALLEL} searches run at once."
        except Exception:
            found = UNAVAILABLE
        results.append({"type": "tool_result", "tool_use_id": call["id"], "content": found})
    return {
        **params,
        "messages": [
            *cast("Sequence[object]", params["messages"]),
            {"role": "assistant", "content": list(content)},
            {"role": "user", "content": results},
        ],
        **({"tool_choice": {"type": "none"}} if last else {}),
    }


async def _resumed(
    request: dict[str, object],
    search: MemorySearch,
    open_stream: Callable[[dict[str, object]], Awaitable[AsyncIterator[Any]]],
) -> AsyncIterator[Any]:
    """The reply after a search, asked for once more if the provider fails before it begins."""
    for last_try in (False, True):
        search.restart_wait()
        begun = False
        try:
            async for event in await open_stream(request):
                begun = begun or event.type == "content_block_start"
                yield event
            return
        except Exception:
            if begun or last_try:
                raise


def _after(held: list[Any], *, spoke: bool) -> list[Any]:
    return [_said(held[0].index, " "), *held] if spoke else held


def _said(index: int, text: str) -> Any:
    from anthropic.types.beta import BetaRawContentBlockDeltaEvent, BetaTextDelta

    return BetaRawContentBlockDeltaEvent(
        type="content_block_delta", index=index, delta=BetaTextDelta(type="text_delta", text=text)
    )


async def stream_with_search(
    stream: AsyncIterator[Any],
    request: dict[str, object],
    search: MemorySearch,
    open_stream: Callable[[dict[str, object]], Awaitable[AsyncIterator[Any]]],
) -> AsyncIterator[Any]:
    """The Anthropic reply `stream`, opened by `request`, with its searches answered inside it.

    The consumer sees neither the calls nor the reasoning around them: replayed on a
    later turn without the call it belongs to, that reasoning would be refused.
    """
    spoke = False
    for round_ in range(MAX_SEARCHES + 1):
        blocks: dict[int, dict[str, Any]] = {}
        arguments: dict[int, str] = {}
        held: list[Any] | None = []
        ending: list[Any] = []
        opening = 0
        try:
            async for event in stream:
                kind = event.type
                if kind == "content_block_start":
                    block = event.content_block.model_dump(exclude_none=True)
                    blocks[event.index] = block
                    if block["type"] != "text":
                        continue
                elif kind == "content_block_delta":
                    block, delta = blocks[event.index], event.delta
                    if delta.type == "text_delta":
                        block["text"] += delta.text
                        opening += len(delta.text)
                    elif delta.type == "input_json_delta":
                        arguments[event.index] = arguments.get(event.index, "") + delta.partial_json
                    elif delta.type == "thinking_delta":
                        block["thinking"] += delta.thinking
                    elif delta.type == "signature_delta":
                        block["signature"] = delta.signature
                    if block["type"] != "text":
                        continue
                elif kind == "content_block_stop" and blocks[event.index]["type"] != "text":
                    continue
                if held is not None and kind.startswith("content_block"):
                    held.append(event)
                    if opening >= OPENING_CHARS:
                        for waiting in _after(held, spoke=spoke):
                            yield waiting
                        spoke, held = True, None
                    continue
                if kind != "message_delta" or held is None:
                    yield event
                    continue
                ending.append(event)
        except Exception:
            # Half an answer must not end as if it were whole, and this half was not heard at all.
            if not spoke or held is None or not search.apology:
                raise
            yield _said(0, f" {search.apology}")
            return
        searching = any(block["type"] == "tool_use" for block in blocks.values())
        if held and searching:
            for index in {note.index for note in held}:
                blocks.pop(index, None)
        elif held:
            for waiting in _after(held, spoke=spoke):
                yield waiting
            spoke = True
        for event in ending:
            yield event
        for index, raw in arguments.items():
            try:
                blocks[index]["input"] = json.loads(raw)
            except ValueError:
                blocks[index]["input"] = {}
        content = [
            block for _, block in sorted(blocks.items())
            if block["type"] != "text" or block["text"].strip()
        ]
        follow_up = await after_searching(request, content, search, last=round_ + 1 == MAX_SEARCHES)
        if follow_up is None:
            return
        request = follow_up
        stream = _resumed(request, search, open_stream)
