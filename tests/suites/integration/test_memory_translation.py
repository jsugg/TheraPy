"""The translation endpoint can render stored claims but never rewrite them."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.knowledge.user_model import UserModel
from therapy.memory import summarizer
from therapy.observability.model import InteractionOperation

URL = "/api/graph/translations"


def _request(model: UserModel) -> dict[str, object]:
    source = model.upsert_node("pattern", "I avoid late meetings.", session_id="old")
    target = model.upsert_node("pattern", "I sleep well.", session_id="old")
    assert source is not None
    assert target is not None
    edge = model.upsert_edge(
        source, target, "supports", statement="This helps me sleep.", session_id="old"
    )
    assert edge is not None
    return {"language": "pt", "items": [
        {"kind": "node", "id": source, "statement": "I avoid late meetings."},
        {"kind": "edge", "id": edge, "statement": "This helps me sleep."},
    ]}


def test_same_language_and_unknown_skip_provider_even_for_old_clients(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(data_dir)
    body = _request(model)
    requests: list[str] = []

    async def translate(system: str, user: str, **kwargs: object) -> str:
        requests.append(user)
        return '{"1":"I restore clocks."}'

    monkeypatch.setattr(summarizer, "complete", translate)
    english = {"language": "en", "items": body["items"]}
    response = client.post(URL, json=english)
    assert not requests
    assert response.status_code == 200
    assert all(row["original"] for row in response.json()["translations"])
    revision = response.json()["revision"]
    statements = ["I prefer tea.", "Ana", "Eu restauro relógios.", "Me gusta correr.", "São Paulo", "Mary"]
    rows = [
        {"kind": "node", "id": model.add_user_statement("goal", text), "statement": text}
        for text in statements
    ]
    graph = client.get("/api/graph").json()
    assert {node["statement"]: node["statement_language"] for node in graph["nodes"]} == {
        "I avoid late meetings.": "en", "I sleep well.": "en", "I prefer tea.": "en",
        "Ana": "und", "Eu restauro relógios.": "pt", "Me gusta correr.": "es",
        "São Paulo": "und", "Mary": "und",
    }
    assert graph["edges"][0]["statement_language"] == "en"
    response = client.post(URL, json={"language": "en", "items": rows[:3]})
    assert response.status_code == 200
    assert [json.loads(user) for user in requests] == [{"1": "Eu restauro relógios."}]
    assert response.json()["translations"] == [
        {**rows[0], "original": True}, {**rows[1], "original": True}, {**rows[2], "statement": "I restore clocks."},
    ]
    model.add_boundary("never_initiate", "meetings")
    assert client.post(URL, json={**english, "revision": revision}).status_code == 409
    assert len(requests) == 1


@pytest.mark.parametrize(("language", "text"), [
    ("pt", "Pintar me ajuda a descansar."),
    ("pt", "Me sinto bem."),
    ("es", "Me gusta el café."),
    ("es", "No me gusta tomar café."),
    ("en", "Lives in São Paulo."),
])
def test_edited_statement_determines_language(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, language: str, text: str,
) -> None:
    model = UserModel(data_dir)
    node = model.upsert_node("pattern", "I paint on Sundays.", session_id="old")
    assert node is not None
    assert model.edit_node(node, statement=text)

    unexpected = AsyncMock(return_value='{}')
    monkeypatch.setattr(summarizer, "complete", unexpected)
    claim = client.get("/api/graph").json()["nodes"][0]
    assert claim["statement_language"] == language
    item = {"kind": "node", "id": node, "statement": text}
    response = client.post(URL, json={"language": language, "items": [item]})
    unexpected.assert_not_called()
    assert response.json()["translations"] == [{**item, "original": True}]


def test_display_only_translation(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(data_dir)
    body = _request(model)
    before = client.get("/api/graph").json()
    requests: list[str] = []

    async def translate(system: str, user: str, **kwargs: object) -> str:
        requests.append(user)
        assert "Portuguese" in system
        assert kwargs["operation"] == InteractionOperation.TOOL
        return json.dumps({"2": "Isso me ajuda a dormir.", "1": "Evito reuniões tarde."})

    monkeypatch.setattr(summarizer, "complete", translate)
    response = client.post(URL, json=body)
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    assert [json.loads(v) for v in requests] == [
        {"1": "I avoid late meetings.", "2": "This helps me sleep."}
    ]
    assert response.json()["revision"]
    assert response.json()["translations"] == [
        {"kind": "node", "id": before["nodes"][0]["id"], "statement": "Evito reuniões tarde."},
        {"kind": "edge", "id": before["edges"][0]["id"], "statement": "Isso me ajuda a dormir."},
    ]
    assert client.get("/api/graph").json() == before


def test_translation_cannot_send_arbitrary_or_stale_text(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(data_dir)
    body = _request(model)
    calls: list[str] = []

    async def unexpected(system: str, user: str, **kwargs: object) -> str:
        calls.append(user)
        return "{}"

    monkeypatch.setattr(summarizer, "complete", unexpected)
    item = {"kind": "node", "id": 1, "statement": "Unrelated text"}
    invalid: list[dict[str, object]] = [
        {"items": []}, {"language": "fr"}, {"items": [item] * 11},
        {"items": [item, item]}, {"items": [{**item, "id": True}]},
        {"items": [{**item, "statement": "x" * 3_001, "id": i} for i in (1, 2)]},
    ]
    for bad in invalid:
        assert client.post(URL, json={**body, **bad}).status_code == 422
    assert client.post(URL, json={**body, "items": [item]}).status_code == 409
    assert model.delete_node(1)
    assert client.post(URL, json=body).status_code == 409
    assert not calls


def test_forget_during_translation_queue_prevents_provider_call(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import AsyncGenerator
    from contextlib import asynccontextmanager

    from therapy.voice import attention

    model = UserModel(data_dir)
    body = _request(model)
    attempts: list[bool] = []

    @asynccontextmanager
    async def queued(kind: str) -> AsyncGenerator[None]:
        assert model.delete_node(1)
        yield

    async def dispatch(*args: object, **kwargs: object) -> str:
        attempts.append(True)
        return "{}"

    monkeypatch.setattr(attention, "my_turn_at_the_machine", queued)
    monkeypatch.setattr(summarizer, "_dispatch", dispatch)
    assert client.post(URL, json=body).status_code == 409
    assert not attempts


@pytest.mark.parametrize("failure", ["revoked", "partial", "duplicate", "unavailable"])
def test_no_partial_or_revoked_translation(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    model = UserModel(data_dir)
    body = _request(model)

    async def translate(system: str, user: str, **kwargs: object) -> str:
        if failure == "revoked":
            model.add_boundary("never_initiate", "meetings")
        if failure == "partial":
            return '{"1":"sensitive"}'
        if failure == "duplicate":
            return '{"1":"a","2":"b","2":"sensitive"}'
        if failure == "unavailable":
            raise RuntimeError("sensitive")
        return '{"1":"sensitive","2":"sensitive"}'

    monkeypatch.setattr(summarizer, "complete", translate)
    response = client.post(URL, json=body)
    assert response.status_code == (409 if failure == "revoked" else 503)
    assert "sensitive" not in response.text


def test_edit_to_previous_batch_invalidates_the_whole_view(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = UserModel(data_dir)
    claims = ["I like reading.", "I like running."]
    rows = [
        {"kind": "node", "id": model.add_user_statement("preference", text), "statement": text}
        for text in claims
    ]
    calls: list[str] = []

    async def translate(system: str, user: str, **kwargs: object) -> str:
        calls.append(user)
        return '{"1":"Traduzido."}'

    monkeypatch.setattr(summarizer, "complete", translate)
    first = client.post(URL, json={"language": "pt", "items": [rows[0]]})
    assert first.status_code == 200
    revision = first.json()["revision"]
    assert revision
    more = {"language": "pt", "items": [rows[1]], "revision": revision}
    assert client.post(URL, json=more).json()["revision"] == revision
    assert model.delete_node(1)
    assert client.post(URL, json=more).status_code == 409
    assert len(calls) == 2


@pytest.mark.parametrize(("original", "unsafe", "safe", "language"), [
    ("No pinto los domingos.", "I paint on Sundays.", "I don't paint on Sundays.", "en"),
    ("I paint on Sundays.", "No pinto los domingos.", "Pinto los domingos.", "es"),
    ("I have no children.", "Tenho filhos.", "Não tenho filhos.", "pt"),
    ("Pinto no domingo.", "I don't paint on Sunday.", "I paint on Sunday.", "en"),
    ("I live in Brazil.", "Não moro no Brasil.", "Moro no Brasil.", "pt"),
    ("I no longer enjoy painting.", "Eu gosto de pintar.", "Já não gosto de pintar.", "pt"),
    ("Ya no quiero correr.", "I want to run.", "I no longer want to run.", "en"),
    ("Não gosto de correr.", "Me gusta correr.", "No me gusta correr.", "es"),
    ("I might visit Ana.", "Vou visitar Ana.", "Talvez eu visite Ana.", "pt"),
    ("I used to play violin.", "Toco el violín.", "Antes tocaba el violín.", "es"),
    ("Eu visitei Ana em 2022.", "I visited Ana in 2026.", "I visited Ana in 2022.", "en"),
    ("My sister is called Ana.", "Mi hermana se llama Eva.", "Mi hermana se llama Ana.", "es"),
    ("Mi hermano se llama José.", "My sister is named José.", "My brother is named José.", "en"),
])
def test_mistranslation_must_not_be_offered_for_review(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
    original: str, unsafe: str, safe: str, language: str,
) -> None:
    node = UserModel(data_dir).add_user_statement("preference", original)
    body = {"language": language, "items": [{"kind": "node", "id": node, "statement": original}]}
    answers = iter([unsafe, safe])

    async def complete(*args: object, **kwargs: object) -> str:
        return json.dumps({"1": next(answers)})

    monkeypatch.setattr(summarizer, "complete", complete)
    response = client.post(URL, json=body)
    assert response.status_code == 503
    assert unsafe not in response.text
    assert client.post(URL, json=body).json()["translations"][0]["statement"] == safe
    assert client.get(f"/api/graph/nodes/{node}").json()["node"]["statement"] == original
