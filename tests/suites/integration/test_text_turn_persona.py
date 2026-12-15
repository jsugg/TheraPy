"""A typed turn is answered by the conversation's character, like a spoken one.

The text path shares the voice path's system prompt (``build_system_prompt``),
so once a persona is the conversation's identity a typed turn owes the same
obligation a spoken one does: a conversation opened as Nico answers as Nico
whether the owner speaks or types. These pin the two halves of that — the prompt
is built from a persona, and the service hands the responder the persona the
session was opened under — and both fail while the text path is stuck on the
default character.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest

from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.responder import Message, system_text
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration


def test_the_text_prompt_is_built_from_the_persona() -> None:
    """The single system string a request/response provider gets is the persona's.

    The voice path already differs by persona; the text path joins the persona
    and the turn's memory into one string, and if it ignores the persona every
    typed turn is answered by the default character no matter the conversation.
    """
    bare = cast("TurnContext", {"note": None})

    luna = system_text(bare, "luna")
    nico = system_text(bare, "nico")

    assert "Luna" in luna, "the text prompt did not name Luna"
    assert "Nico" in nico, "the text prompt did not name Nico"
    assert luna != nico, "the persona did not change the text prompt"


def test_a_typed_turn_answers_as_the_sessions_persona(tmp_path: Path) -> None:
    """The service reads the persona off the session, not a client global.

    The responder gets the stored persona when a typed turn continues a
    conversation opened as Nico.
    """
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    session_id = store.create_session(persona="nico")

    captured = _CapturingResponder()
    service = TextTurnService(
        store=store,
        model=model,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
        responder=captured,
    )

    asyncio.run(service.turn("olá", "pt", session_id=session_id))

    assert captured.persona == "nico", (
        "the typed turn was not answered as the session's persona"
    )


class _CapturingResponder:
    """A responder that records the persona it was handed and answers trivially."""

    def __init__(self) -> None:
        self.persona: str | None = "<never called>"

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: str = "standard",
    ) -> str:
        self.persona = persona
        return "noted"
