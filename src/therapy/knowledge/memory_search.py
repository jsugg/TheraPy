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
UNAVAILABLE: Final = "The search is unavailable right now. Say so instead of guessing."

SEARCH_TOOL: Final[dict[str, object]] = {
    "name": "search_past_conversations",
    "description": (
        "Search this user's earlier conversations with you, by subject, date or both. Returns the "
        "date, the summary and the user's own matching words. Use it when the user refers to "
        "something from an earlier conversation that is not already in your context. Do not use it "
        "for anything else, and do not tell the user that you are searching. Search before you say "
        "that nothing fits or ask for a clue, even when your context says to use only the evidence "
        "supplied there. Never guess when nothing is found."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Words to look for. Summaries are in English and the user's words are in the "
                    "language they spoke, so include both when they differ."
                ),
            },
            "from_date": {"type": "string", "description": "First local day, YYYY-MM-DD."},
            "to_date": {"type": "string", "description": "Last local day, YYYY-MM-DD."},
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
    """The follow-up request that answers `content`'s searches, or None when it has none."""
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
    *,
    spoke: bool,
) -> AsyncIterator[Any]:
    """The reply after a search. Half an answer must not end as if it were whole."""
    from anthropic.types.beta import BetaRawContentBlockStartEvent, BetaTextBlock

    for attempt in (1, 2):
        search.restart_wait()
        begun = False
        try:
            async for event in await open_stream(request):
                begun = begun or event.type == "content_block_start"
                yield event
            return
        except Exception:
            if begun or (attempt == 2 and not (spoke and search.apology)):
                raise
    yield BetaRawContentBlockStartEvent(
        type="content_block_start", index=0, content_block=BetaTextBlock(type="text", text="")
    )
    yield _said(0, search.apology)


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
        async for event in stream:
            kind = event.type
            if kind == "content_block_start":
                block = event.content_block.model_dump(exclude_none=True)
                blocks[event.index] = block
                if block["type"] != "text":
                    continue
                if spoke and round_:
                    yield _said(event.index, " ")
            elif kind == "content_block_delta":
                block, delta = blocks[event.index], event.delta
                if delta.type == "text_delta":
                    block["text"] += delta.text
                    spoke = True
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
        stream = _resumed(request, search, open_stream, spoke=spoke)
