from __future__ import annotations

from typing import cast

import pytest

pytest.importorskip("pipecat")

from pipecat.adapters.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.services.ollama.llm import OLLamaLLMService

from therapy.dialogue.policy import language_switch_note, plain_text_reply_note
from therapy.integrations.pipecat import pipeline


def _roles_and_texts(params: dict[str, object]) -> list[tuple[str, str]]:
    messages = cast("list[dict[str, object]]", params["messages"])
    return [(str(m["role"]), str(m["content"])) for m in messages]


def test_ollama_reads_the_language_note_in_the_turn_it_is_for() -> None:
    """Ollama's chat template hoists every system message to the top of the prompt.

    Measured on therapy-smollm3-capped after 12 Spanish turns: a switch note
    sent as a system message just before the English turn changed nothing (2 of
    5 replies in English, the same as with no note), while the same words
    inside the user turn gave 5 of 5. The note has to reach the model as part
    of the user's turn, not as a system message the template moves away.
    """
    switch, plain = language_switch_note("en"), plain_text_reply_note("en")
    service = pipeline._local_reply_service()(  # pyright: ignore[reportPrivateUsage]
        settings=OLLamaLLMService.Settings(model="therapy-smollm3-capped"),
        base_url="http://127.0.0.1:11434/v1",
    )

    invocation = OpenAILLMInvocationParams(
        messages=[
            {"role": "system", "content": "You are TheraPy."},
            {"role": "user", "content": "Hola, ¿cómo estás?"},
            {"role": "assistant", "content": "Bien, gracias."},
            {"role": "system", "content": switch},
            {"role": "system", "content": plain},
            {"role": "user", "content": "Awesome, it works now."},
        ],
        tools=[],
        tool_choice="none",
    )
    params = cast(
        "dict[str, object]",
        service.build_chat_completion_params(invocation),  # pyright: ignore[reportUnknownMemberType]
    )

    sent = _roles_and_texts(params)
    assert sent[0] == ("system", "You are TheraPy.")
    assert all(role != "system" for role, _ in sent[1:]), (
        f"a note reached Ollama as a system message after the conversation began: {sent}"
    )
    last_turn = "\n\n".join(text for role, text in sent[3:] if role == "user")
    assert last_turn == f"{switch}\n\n{plain}\n\nAwesome, it works now."


def test_ollama_keeps_memory_and_voice_tone_notes_as_system_role() -> None:
    """Only language/formatting notes are rewritten; memory and SER notes stay system."""
    from therapy.knowledge.context import MEMORY_MARKER

    service = pipeline._local_reply_service()(  # pyright: ignore[reportPrivateUsage]
        settings=OLLamaLLMService.Settings(model="therapy-smollm3-capped"),
        base_url="http://127.0.0.1:11434/v1",
    )
    switch = language_switch_note("en")
    invocation = OpenAILLMInvocationParams(
        messages=[
            {"role": "system", "content": "You are TheraPy."},
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "¡Hola!"},
            {"role": "system", "content": f"{MEMORY_MARKER}\nnever_initiate: divorce"},
            {
                "role": "system",
                "content": "Voice-tone estimate for the user's next message: calm.",
            },
            {"role": "system", "content": switch},
            {"role": "user", "content": "Hi, switching to English."},
        ],
        tools=[],
        tool_choice="none",
    )
    params = cast(
        "dict[str, object]",
        service.build_chat_completion_params(invocation),  # pyright: ignore[reportUnknownMemberType]
    )
    roles = [role for role, _ in _roles_and_texts(params)]
    assert roles == ["system", "user", "assistant", "system", "system", "user", "user"]
