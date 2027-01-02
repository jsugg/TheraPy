from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import httpx
import pytest

from therapy.dialogue.policy import plain_text_reply_note, reply_language_reminder
from therapy.dialogue.responder import Message, make_text_responder
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.server.schemas import TurnRequest


@pytest.fixture
def outcomes() -> list[int | BaseException]:
    return []


@pytest.fixture
def requests(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[int | BaseException],
) -> list[dict[str, object]]:
    captured: list[dict[str, object]] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **_kwargs: object
    ) -> httpx.Response:
        captured.append(json.loads(request.content))
        outcome = outcomes.pop(0) if outcomes else 200
        if isinstance(outcome, BaseException):
            raise outcome
        payload = (
            {
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "test", "content": [{"type": "text", "text": "Reply."}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
            if request.url.path.endswith("/messages")
            else {"choices": [{"message": {"content": "Reply."}}]}
        )
        return httpx.Response(outcome, json=payload, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return captured


def _system_text(request: dict[str, object], provider: str, messages: list[Message]) -> str:
    if provider != "anthropic":
        return messages[0]["content"]
    raw = request["system"]
    if isinstance(raw, str):
        return raw
    assert isinstance(raw, list)
    blocks = cast(list[dict[str, object]], raw)
    return "\n\n".join(cast(str, block["text"]) for block in blocks)


@pytest.mark.parametrize("provider", ["ollama", "openrouter", "anthropic"])
def test_each_text_request_carries_only_its_selected_reply_language(
    provider: str,
    monkeypatch: pytest.MonkeyPatch,
    requests: list[dict[str, object]],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    responder = make_text_responder()
    history: list[Message] = [
        {"role": "user", "content": "I am tired."},
        {"role": "assistant", "content": "What would help?"},
    ]
    memory = "The user finds transitions difficult."
    for language, text in [
        ("es", "Estoy bien, todo ok"),
        ("pt", "Estou bem, tudo ok"),
        ("en", "Actually, things have been hard lately"),
        ("es", "Keep answering in my pinned language, please"),
    ]:
        before = [dict(message) for message in history]
        reply = asyncio.run(responder.respond(
            text, cast(TurnContext, {"note": memory}), history=history,
            language=language, persona="nico",
        ))
        assert reply == "Reply."
        request = requests[-1]
        messages = cast(list[Message], request["messages"])
        system = _system_text(request, provider, messages)
        if provider == "anthropic":
            assert messages[-1]["role"] == "system"
            system += "\n\n" + messages[-1]["content"]
            messages = messages[:-1]
        else:
            messages = messages[1:]
        assert reply_language_reminder(language) in system
        assert plain_text_reply_note(language) in system
        assert system.endswith(
            f"{memory}\n\n{reply_language_reminder(language)}\n{plain_text_reply_note(language)}"
        )
        for other in {"es", "en", "pt"} - {language}:
            assert reply_language_reminder(other) not in system
        assert "Nico" in system
        assert memory in system
        expected: list[object] = [*before, {"role": "user", "content": text}]
        if provider == "anthropic":
            expected[-2] = {"role": "assistant", "content": [
                {"type": "text", "text": before[-1]["content"], "cache_control": {"type": "ephemeral"}},
            ]}
        assert messages == expected
        assert history == before
        history.extend([
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply},
        ])
    assert len(requests) == 4


@pytest.mark.parametrize("provider", ["ollama", "openrouter", "anthropic"])
@pytest.mark.parametrize(
    ("text", "detected"),
    [("Necesito ayuda para dormir.", "es"), ("Preciso de ajuda para dormir.", "pt")],
)
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("retry", ["none", "provider", "resubmission"])
def test_http_language_omission_and_override_reach_each_provider_and_retry(
    provider: str, text: str, detected: str, explicit: bool, retry: str,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    requests: list[dict[str, object]], outcomes: list[int | BaseException],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)

    def assemble(
        _self: ContextAssembler, _text: str, _session: str,
        *, require_stored_session: bool = False,
    ) -> TurnContext:
        return cast(TurnContext, {"note": "Memory."})

    monkeypatch.setattr(ContextAssembler, "assemble", assemble)
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    service = TextTurnService(store=store, model=model)
    payload: dict[str, object] = {"text": text}
    if explicit:
        payload["language"] = "en"
    body = TurnRequest.model_validate(payload)
    expected = "en" if explicit else detected

    if retry == "provider":
        outcomes.append(400)
    elif retry == "resubmission":
        outcomes.append(asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(service.turn(body.text, body.language, submission_id="same-turn"))
        body = TurnRequest.model_validate({
            "text": "Changed text on resend", "language": "pt" if explicit else "en",
        })
        service = TextTurnService(store=store, model=model)

    result = asyncio.run(service.turn(body.text, body.language, submission_id="same-turn"))
    assert result.reply == "Reply."
    assert len(requests) == (1 if retry == "none" else 2)
    for request in requests:
        messages = cast(list[Message], request["messages"])
        system = _system_text(request, provider, messages)
        assert system.endswith(
            f"{reply_language_reminder(expected)}\n{plain_text_reply_note(expected)}"
        )
        assert messages[-1] == {"role": "user", "content": text}
    rows = store.session_turns(result.session_id)
    assert [row["language"] for row in rows] == [expected, expected]
