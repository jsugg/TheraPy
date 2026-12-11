from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import cast

import pytest

pytest.importorskip("pipecat")

from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from pipecat.adapters.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.ollama.llm import OLLamaLLMService

from therapy.integrations.pipecat import pipeline

LOOP = "Entendo. Estou aqui para ajudar. Como posso apoiar você hoje?"


def _service() -> OLLamaLLMService:
    return pipeline._local_reply_service()(  # pyright: ignore[reportPrivateUsage]
        settings=OLLamaLLMService.Settings(model="therapy-smollm3-capped"),
        base_url="http://127.0.0.1:11434/v1",
    )


def _chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="reply",
        choices=[Choice(index=0, delta=ChoiceDelta(content=text), finish_reason=None)],
        created=0,
        model="therapy-smollm3-capped",
        object="chat.completion.chunk",
    )


class _Stream:
    def __init__(self, words: Sequence[str], gate: asyncio.Event | None = None) -> None:
        self._words = words
        self._gate = gate
        self.closed = False

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self._chunks()

    async def _chunks(self) -> AsyncIterator[ChatCompletionChunk]:
        for i, word in enumerate(self._words):
            if self._gate is not None and i == len(self._words) - 1:
                await self._gate.wait()
            yield _chunk(word)

    async def close(self) -> None:
        self.closed = True


class _Model:
    """The reply model's client: each request gets the next scripted reply."""

    def __init__(
        self, *replies: Sequence[str], gate: asyncio.Event | None = None
    ) -> None:
        self._replies = list(replies)
        self._gate = gate
        self.requests: list[list[dict[str, object]]] = []
        self.chat = self
        self.completions = self

    async def create(self, **params: object) -> _Stream:
        self.requests.append(cast("list[dict[str, object]]", params["messages"]))
        return _Stream(
            self._replies[min(len(self.requests), len(self._replies)) - 1], self._gate
        )


def _words(text: str) -> list[str]:
    return [w + " " for w in text.split()]


def _conversation(*turns: tuple[str, str]) -> LLMContext:
    return LLMContext(
        messages=[
            {"role": "system", "content": "You are TheraPy."},
            *({"role": role, "content": text} for role, text in turns),  # pyright: ignore[reportArgumentType]
        ]
    )


async def _spoken(service: OLLamaLLMService, context: LLMContext) -> str:
    stream = await service.get_chat_completions(context)
    said = ""
    async for chunk in stream:
        said += chunk.choices[0].delta.content or ""
    await stream.close()
    return said.strip()


def test_a_reply_said_more_than_once_never_reaches_the_model_again() -> None:
    """Session 578ebf33 (2026-12-07): after five identical Portuguese replies in
    the history, the next Spanish turn was answered with the same sentence in
    Spanish 7 of 10 times. A reply said twice only teaches it to be said again.
    """
    service = _service()
    history: list[dict[str, str]] = [
        {"role": "system", "content": "You are TheraPy."},
        {"role": "user", "content": "Eu estou falando português."},
        {"role": "assistant", "content": LOOP},
        {"role": "user", "content": "Estou testando o aplicativo."},
        {
            "role": "assistant",
            "content": "entendo, estou aqui para ajudar: como posso apoiar voce hoje",
        },
        {"role": "user", "content": "Agora estou interrompendo."},
        {"role": "assistant", "content": "Você quer me contar como foi?"},
        {"role": "user", "content": "Vamos a ver qué sucede."},
    ]
    invocation = OpenAILLMInvocationParams(
        messages=[dict(m) for m in history],  # pyright: ignore[reportArgumentType]
        tools=[],
        tool_choice="none",
    )

    params = cast(
        "dict[str, object]",
        service.build_chat_completion_params(invocation),  # pyright: ignore[reportUnknownMemberType]
    )

    sent = [
        m["content"]
        for m in cast("list[dict[str, str]]", params["messages"])
        if m["role"] == "assistant"
    ]
    assert sent == ["Você quer me contar como foi?"], sent
    assert invocation["messages"] == history, "the stored conversation was changed"


def test_a_reply_that_repeats_the_previous_one_is_dropped_unheard_and_asked_again() -> (
    None
):
    model = _Model(
        _words(LOOP), _words("Você está testando o que acontece quando me interrompe?")
    )
    service = _service()
    service._client = model  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    context = _conversation(
        ("user", "Estou testando o aplicativo."),
        ("assistant", LOOP),
        ("user", "Agora, por exemplo, estou interrompendo."),
    )

    said = asyncio.run(_spoken(service, context))

    assert said == "Você está testando o que acontece quando me interrompe?"
    assert len(model.requests) == 2
    assert all(m.get("content") != LOOP for m in model.requests[1]), (
        "asked again with the reply it repeated still in front of it"
    )
    assert cast("dict[str, object]", context.get_messages()[2])["content"] == LOOP, (
        "the stored conversation was changed"
    )


def test_a_near_verbatim_repeat_is_asked_for_again() -> None:
    previous = "Entiendo. Estoy aquí para ayudar. ¿Cómo puedo apoyarte hoy?"
    model = _Model(
        _words("Entiendo. Estoy aquí para escucharte. Como puedo apoyarte hoy?"),
        _words("Me interrumpiste justo a mitad de frase. ¿Qué querías ver?"),
    )
    service = _service()
    service._client = model  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    said = asyncio.run(
        _spoken(
            service,
            _conversation(
                ("user", "Vamos a intentar."),
                ("assistant", previous),
                ("user", "ahora te interrumpí vamos a ver qué sucede"),
            ),
        )
    )

    assert said == "Me interrumpiste justo a mitad de frase. ¿Qué querías ver?"


def test_a_model_that_only_repeats_still_answers_after_a_bounded_number_of_asks() -> (
    None
):
    model = _Model(_words(LOOP))
    service = _service()
    service._client = model  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    said = asyncio.run(
        _spoken(
            service,
            _conversation(("user", "Oi"), ("assistant", LOOP), ("user", "Oi de novo")),
        )
    )

    assert said == LOOP
    assert len(model.requests) <= 3


def test_a_different_reply_is_passed_on_before_it_is_finished() -> None:
    """The guard costs a turn that does not repeat nothing: its first words go
    to the voice while the model is still writing the rest."""
    gate = asyncio.Event()
    model = _Model(
        _words("Claro que sim, vamos falar do seu trabalho e do que te cansa."),
        gate=gate,
    )
    service = _service()
    service._client = model  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    async def first_words() -> str:
        stream = await service.get_chat_completions(
            _conversation(
                ("user", "Oi"),
                ("assistant", LOOP),
                ("user", "Quero falar do trabalho."),
            )
        )
        said = ""
        iterator = aiter(stream)
        while "trabalho" not in said:
            chunk = await asyncio.wait_for(anext(iterator), timeout=1)
            said += chunk.choices[0].delta.content or ""
        gate.set()
        await stream.close()
        return said

    assert "Claro que sim" in asyncio.run(first_words())


_LOOKUP = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "remember", "arguments": "{}"},
}


def _tool_turns() -> list[dict[str, object]]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [_LOOKUP]},
        {"role": "tool", "tool_call_id": "call_1", "content": "nothing stored"},
    ]


def test_tool_call_turns_are_never_dropped_as_repeated_replies() -> None:
    history: list[dict[str, object]] = [
        {"role": "system", "content": "You are TheraPy."},
        {"role": "user", "content": "Do you remember me?"},
        *_tool_turns(),
        {"role": "assistant", "content": "I don't have anything saved yet."},
        {"role": "user", "content": "And now?"},
        *_tool_turns(),
    ]

    kept = pipeline._without_repeated_replies(history)  # pyright: ignore[reportPrivateUsage, reportArgumentType]

    assert kept == history


def test_the_retry_note_goes_before_the_owner_turn_not_inside_a_tool_exchange() -> None:
    model = _Model(_words(LOOP), _words("Agora sim, uma resposta nova."))
    service = _service()
    service._client = model  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    context = LLMContext(
        messages=[
            {"role": "system", "content": "You are TheraPy."},
            {"role": "user", "content": "Oi"},
            {"role": "assistant", "content": LOOP},
            {"role": "user", "content": "Você lembra de mim?"},
            *_tool_turns(),  # pyright: ignore[reportArgumentType]
        ]
    )

    said = asyncio.run(_spoken(service, context))

    assert said == "Agora sim, uma resposta nova."
    retried = model.requests[1]
    roles = [m["role"] for m in retried]
    assert roles[-3:] == ["user", "assistant", "tool"], roles
    assert retried[-4]["role"] == "user"
    assert "new words" in str(retried[-4]["content"])


def _tool_chunk() -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="reply",
        choices=[
            Choice(
                index=0,
                delta=ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            id="call_1",
                            type="function",
                            function=ChoiceDeltaToolCallFunction(
                                name="remember", arguments="{}"
                            ),
                        )
                    ]
                ),
                finish_reason=None,
            )
        ],
        created=0,
        model="therapy-smollm3-capped",
        object="chat.completion.chunk",
    )


class _ToolStream(_Stream):
    async def _chunks(self) -> AsyncIterator[ChatCompletionChunk]:
        yield _tool_chunk()
        assert self._gate is not None
        await self._gate.wait()
        yield _chunk("")


def test_a_tool_call_is_passed_on_as_soon_as_it_arrives() -> None:
    gate = asyncio.Event()

    async def first() -> ChatCompletionChunk:
        stream = pipeline._RepeatGuardedReply(  # pyright: ignore[reportPrivateUsage]
            _ToolStream([], gate),  # pyright: ignore[reportArgumentType]
            LOOP,
            _no_retry,  # pyright: ignore[reportArgumentType]
        )
        try:
            return await asyncio.wait_for(anext(aiter(stream)), timeout=1)
        finally:
            gate.set()
            await stream.close()

    chunk = asyncio.run(first())
    assert chunk.choices[0].delta.tool_calls


async def _no_retry() -> _Stream:
    raise AssertionError("asked again")


def test_the_guarded_reply_is_an_async_context_manager_that_closes_its_stream() -> None:
    inner = _Stream(_words("Uma resposta qualquer."))

    async def use() -> str:
        said = ""
        async with pipeline._RepeatGuardedReply(  # pyright: ignore[reportPrivateUsage]
            inner,  # pyright: ignore[reportArgumentType]
            LOOP,
            _no_retry,  # pyright: ignore[reportArgumentType]
        ) as stream:
            async for chunk in stream:
                said += chunk.choices[0].delta.content or ""
        return said

    assert asyncio.run(use()).strip() == "Uma resposta qualquer."
    assert inner.closed


def test_a_cancelled_reply_closes_the_stream_it_was_reading() -> None:
    gate = asyncio.Event()
    inner = _Stream(_words("Claro, vamos falar disso agora."), gate)

    async def cancel() -> None:
        guarded = pipeline._RepeatGuardedReply(  # pyright: ignore[reportPrivateUsage]
            inner,  # pyright: ignore[reportArgumentType]
            LOOP,
            _no_retry,  # pyright: ignore[reportArgumentType]
        )
        iterator = aiter(guarded)
        while True:
            pending = asyncio.ensure_future(anext(iterator))
            done, _ = await asyncio.wait({pending}, timeout=0.2)
            if not done:
                break
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

    asyncio.run(cancel())
    assert inner.closed, "a cancelled reply left its stream open"


def test_a_reply_closed_while_asked_again_closes_the_new_stream() -> None:
    asked = asyncio.Event()
    answer = asyncio.Event()
    retried = _Stream(_words("Uma resposta nova."))

    async def again() -> _Stream:
        asked.set()
        await answer.wait()
        return retried

    async def close_midway() -> None:
        guarded = pipeline._RepeatGuardedReply(  # pyright: ignore[reportPrivateUsage]
            _Stream(_words(LOOP)),  # pyright: ignore[reportArgumentType]
            LOOP,
            again,  # pyright: ignore[reportArgumentType]
        )
        reading = asyncio.ensure_future(anext(aiter(guarded)))
        await asyncio.wait_for(asked.wait(), timeout=1)
        await guarded.close()
        answer.set()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(reading, timeout=1)

    asyncio.run(close_midway())
    assert retried.closed, "the stream asked for after close was left open"


def test_concurrent_replies_do_not_see_each_others_retry() -> None:
    """A retry waiting on the model must not leak its 'say something new' note
    into a different reply built on the same service meanwhile."""
    release = asyncio.Event()

    class _Blocking(_Model):
        async def create(self, **params: object) -> _Stream:
            self.requests.append(cast("list[dict[str, object]]", params["messages"]))
            if len(self.requests) == 2:
                await release.wait()
                return _Stream(_words("Uma resposta nova."))
            if len(self.requests) == 1:
                return _Stream(_words(LOOP))
            return _Stream(_words("Outra conversa."))

    model = _Blocking()
    service = _service()
    service._client = model  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    async def both() -> None:
        first = asyncio.ensure_future(
            _spoken(
                service,
                _conversation(("user", "Oi"), ("assistant", LOOP), ("user", "Oi")),
            )
        )
        while len(model.requests) < 2:
            await asyncio.sleep(0.01)
        await _spoken(service, _conversation(("user", "Outra pessoa.")))
        release.set()
        await first

    asyncio.run(both())
    other = model.requests[2]
    assert not any("new words" in str(m.get("content")) for m in other), other
