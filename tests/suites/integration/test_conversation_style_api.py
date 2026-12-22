"""Conversation style over HTTP, and the typed turn that reads it."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.suites.integration.test_accounts_api import (
    Accounts,
    _accounts,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.policy import access_for
from therapy.dialogue import responder as responder_module
from therapy.dialogue.responder import Message, system_text
from therapy.dialogue.styles import ConversationStyle
from therapy.knowledge.context import TurnContext
from therapy.memory import MemoryStore
from therapy.observability.model import HTTP_ROUTE_MANIFEST

pytestmark = pytest.mark.integration

STYLES = ["standard", "short_clear", "to_the_point"]


class _Recorder:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: ConversationStyle = "standard",
    ) -> str:
        del text, history
        self.prompts.append(system_text(context, persona, language=language, style=style))
        return "Noted."


@pytest.fixture(autouse=True)
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    # Set test mode before the shared client starts the app lifespan.
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    recording = _Recorder()
    monkeypatch.setattr(responder_module, "make_text_responder", lambda: recording)
    return recording


def test_get_answers_standard_until_a_style_is_chosen(client: HttpTestClient) -> None:
    response = client.get("/api/preferences")
    assert response.status_code == 200
    assert response.json() == {"conversation_style": "standard", "conversation_style_user_set": False, "styles": STYLES,
                               "voice_timing": "normal", "voice_speed": 1.0, "reading_comfort": "normal",
                               "memory_search": "off", "memory_search_supported": True,
                               "tts_speed_supported": True}


@pytest.mark.parametrize("style", STYLES)
def test_put_stores_the_style_and_answers_the_same_shape(
    client: HttpTestClient, data_dir: Path, style: str
) -> None:
    response = client.put("/api/preferences/conversation-style", json={"style": style})
    assert response.status_code == 200, response.text
    assert response.json() == {"conversation_style": style, "conversation_style_user_set": True, "styles": STYLES,
                               "voice_timing": "normal", "voice_speed": 1.0, "reading_comfort": "normal",
                               "memory_search": "off", "memory_search_supported": True,
                               "tts_speed_supported": True}
    assert client.get("/api/preferences").json()["conversation_style"] == style
    assert MemoryStore(data_dir).get_conversation_style() == style


@pytest.mark.parametrize("body", [{"style": "kids"}, {"style": None}, {}, {"style": 1}])
def test_an_unknown_style_is_refused(client: HttpTestClient, body: object) -> None:
    client.put("/api/preferences/conversation-style", json={"style": "short_clear"})
    response = client.put("/api/preferences/conversation-style", json=body)
    assert response.status_code == 422
    assert client.get("/api/preferences").json()["conversation_style"] == "short_clear"


def test_both_routes_are_declared_and_open_to_every_account() -> None:
    declared = {(route.method, route.path) for route in HTTP_ROUTE_MANIFEST}
    assert ("GET", "/api/preferences") in declared
    assert ("PUT", "/api/preferences/conversation-style") in declared
    assert access_for("GET", "/api/preferences") == "account"
    assert access_for("PUT", "/api/preferences/conversation-style") == "account"


def test_a_typed_turn_is_answered_in_the_stored_style(
    client: HttpTestClient, recorder: _Recorder
) -> None:
    assert client.post("/api/turn", json={"text": "Hi", "language": "en"}).status_code == 200
    assert "# Conversation style: Open conversation" in recorder.prompts[-1]

    client.put("/api/preferences/conversation-style", json={"style": "short_clear"})
    assert client.post("/api/turn", json={"text": "Hi", "language": "en"}).status_code == 200
    assert "# Conversation style: Short and clear" in recorder.prompts[-1]
    assert "Socratic" not in recorder.prompts[-1]


def test_one_accounts_style_never_reaches_another_accounts_turn(
    data_dir: Path,
    client: HttpTestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorder: _Recorder,
) -> None:
    with accounts_required(monkeypatch):
        accounts: Accounts = _accounts(data_dir, client)
        chosen = accounts.member.put(
            "/api/preferences/conversation-style", json={"style": "short_clear"}
        )
        assert chosen.status_code == 200, chosen.text
        assert accounts.owner.get("/api/preferences").json()["conversation_style"] == "standard"

        answered = accounts.owner.post("/api/turn", json={"text": "Hi", "language": "en"})
        assert answered.status_code == 200, answered.text
        assert "# Conversation style: Open conversation" in recorder.prompts[-1]

        answered = accounts.member.post("/api/turn", json={"text": "Hi", "language": "en"})
        assert answered.status_code == 200, answered.text
        assert "# Conversation style: Short and clear" in recorder.prompts[-1]
        assert MemoryStore(accounts.member_root).get_conversation_style() == "short_clear"
        assert MemoryStore(data_dir).get_conversation_style() == "standard"


def test_accessibility_preferences_are_synced_and_persisted(client: HttpTestClient, data_dir: Path) -> None:
    assert client.get("/api/preferences").json()["memory_search"] == "off"
    values = {
        "voice_timing": "extra_patient", "voice_speed": 0.85, "reading_comfort": "spacious",
        "memory_search": "on",
    }
    result = client.patch("/api/preferences", json=values)
    assert result.status_code == 200
    assert {key: result.json()[key] for key in values} == values
    assert {key: client.get("/api/preferences").json()[key] for key in values} == values
    assert client.patch("/api/preferences", json={"voice_timing": "other"}).status_code == 422
    assert client.patch("/api/preferences", json={"memory_search": "maybe"}).status_code == 422
    assert MemoryStore(data_dir).get_voice_speed() == 0.85
    assert MemoryStore(data_dir).get_memory_search()


@pytest.mark.parametrize(("provider", "supported"), [("anthropic", True), ("ollama", False)])
def test_memory_search_is_offered_only_where_the_model_can_run_it(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, provider: str, supported: bool
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    assert client.get("/api/preferences").json()["memory_search_supported"] is supported
