"""Memory retrieval should understand the language the owner used for a fact."""

from pathlib import Path

import pytest

from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy.knowledge.context import (
    RECENT_MARKER,
    ContextAssembler,
    ContextBudget,
    replace_longitudinal_context,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.store import RowDict

VIOLIN = "The user studies violin on Saturdays."
PIANO = "The user studies piano on Saturdays."
CLOCKS = "The user has restored antique watches/clocks for fifteen years."
QUESTION = "O que você lembra sobre o meu estudo de violino?"


def _claim(
    app: ContextAssembler, statement: str, quote: str,
    *, language: str = "pt", kind: str = "pattern", private: bool = False,
) -> int:
    sid = app.store.create_session()
    turn = app.store.add_turn(sid, "user", "text", language, quote)
    node_id = app.model.upsert_node(
        kind, statement, session_id=sid, never_initiate=private,
        quotes=[{"text": quote, "language": language, "turn_id": turn}],
    )
    assert node_id is not None
    app.store.end_session(sid)
    return node_id


def _app(root: Path) -> ContextAssembler:
    return ContextAssembler(UserModel(root), MemoryStore(root), embedder=CrowdedEmbedder())


@pytest.mark.parametrize(("language", "question", "statement", "quote"), [
    ("pt", QUESTION, VIOLIN, "Também estudo violino aos sábados."),
    ("pt", "O que você lembra dos meus relógios?", CLOCKS, "Eu restauro relógios antigos há quinze anos."),
    ("es", "¿Qué recuerdas de mi ajedrez?", "I play chess on Fridays.", "Juego al ajedrez los viernes."),
    ("pt", "O que você lembra das minhas orquídeas?", "I grow orchids.", "Cuido de orquídeas."),
])
def test_explicit_recall_matches_the_owners_words_after_reopening(
    tmp_path: Path, language: str, question: str, statement: str, quote: str,
) -> None:
    first = _app(tmp_path)
    _claim(first, statement, quote, language=language)
    _claim(first, PIANO, "Também estudo piano aos sábados.")
    app = _app(tmp_path)
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "text", language, question)
    result = app.assemble(question, sid, require_stored_session=True)
    messages = str(replace_longitudinal_context([], result["note"]))
    messages = messages.split(RECENT_MARKER)[0]
    assert f"(observation) {statement}" in messages
    assert PIANO not in messages
    assert quote not in messages
    assert all(not node["quotes"] for node in result["graph"]["walk_nodes"])


def test_overview_can_recall_an_evidenced_routine_and_exhausts_once(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _claim(app, VIOLIN, "Também estudo violino aos sábados.")
    _claim(app, CLOCKS, "Eu restauro relógios antigos há quinze anos.", kind="identity_fact")
    app.model.upsert_node("pattern", PIANO, session_id="unverified")
    sid = app.store.create_session()
    question = "O que você lembra de mim?"
    result = app.assemble(question, sid)
    note = result["note"] or ""
    assert VIOLIN in note
    assert CLOCKS in note
    assert PIANO not in note
    app.store.add_turn(sid, "user", "text", "pt", question)
    app.store.add_turn(sid, "assistant", "text", "pt", "Você estuda violino e restaura relógios.")
    more = app.assemble("E o que mais você lembra?", sid)["note"] or ""
    assert VIOLIN not in more
    assert CLOCKS not in more


def test_source_anchor_never_confers_permission_or_ignores_dates(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _claim(app, VIOLIN, "Também estudo violino aos sábados.", private=True)
    _claim(app, CLOCKS, "Eu restauro relógios antigos há quinze anos.")
    app.model.add_boundary("never_initiate", "relógios")
    sid = app.store.create_session()
    for topic in (QUESTION, "O que você lembra dos meus relógios?", "O que você lembra de mim?",
                  "E o que mais você lembra?", "Olá", "Não quero falar de violino."):
        note = app.assemble(topic, sid)["note"] or ""
        assert CLOCKS not in note, topic
        assert VIOLIN not in note, topic


def test_source_anchor_respects_semantic_floor_and_time_scope(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _claim(app, VIOLIN, "Também estudo violino aos sábados.")
    sid = app.store.create_session()
    for topic in ("O que você lembra sobre violino antes da nossa última conversa?",
                  "O que você lembra da nossa última conversa?", "O que você lembra de piano?",
                  "Qual é a origem do violino?", "Não quero falar de violino."):
        assert VIOLIN not in (app.assemble(topic, sid)["note"] or ""), topic
    strict = ContextAssembler(
        app.model, app.store, embedder=CrowdedEmbedder(), budget=ContextBudget(node_threshold=1.1),
    )
    assert VIOLIN not in (strict.assemble(QUESTION, sid)["note"] or "")


@pytest.mark.parametrize("change", ["assistant", "removed", "invalidated", "edited"])
def test_only_current_owner_evidence_can_anchor_a_claim(tmp_path: Path, change: str) -> None:
    app = _app(tmp_path)
    sid = app.store.create_session()
    quote = "Também estudo violino aos sábados."
    turn = app.store.add_turn(
        sid, "assistant" if change == "assistant" else "user", "text", "pt",
        "Eu estudo flauta." if change == "removed" else quote,
    )
    node = app.model.upsert_node(
        "pattern", VIOLIN, session_id=sid,
        quotes=[{"text": quote, "language": "pt", "turn_id": turn}],
    )
    assert node is not None
    if change == "invalidated":
        app.model.delete_session_evidence(sid)
    if change == "edited":
        assert app.model.edit_node(node, statement=PIANO)
    app.store.end_session(sid)
    note = app.assemble(QUESTION, app.store.create_session())["note"] or ""
    assert VIOLIN not in note
    assert PIANO not in note


def test_followup_matches_only_fresh_evidence_on_the_requested_topic(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _claim(app, VIOLIN, "Também estudo violino aos sábados.")
    _claim(app, PIANO, "Também estudo piano aos sábados.")
    performance = "I play the violin in an orchestra."
    _claim(app, performance, "Toco violino na orquestra.")
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "text", "pt", QUESTION)
    app.store.add_turn(sid, "assistant", "text", "pt", "Você estuda violino aos sábados.")
    result = app.assemble("E o que mais você lembra?", sid)
    note = result["note"] or ""
    assert performance in note
    assert VIOLIN not in note
    assert PIANO not in note


def test_source_language_match_does_not_survive_an_edit_during_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app(tmp_path)
    node = _claim(app, VIOLIN, "Também estudo violino aos sábados.")
    sid = app.store.create_session()
    read_episodes = app.store.episodic_summaries

    def edit_after_graph() -> list[RowDict]:
        assert app.model.edit_node(node, statement=PIANO)
        return read_episodes()

    monkeypatch.setattr(app.store, "episodic_summaries", edit_after_graph)
    note = app.assemble(QUESTION, sid)["note"] or ""
    assert PIANO not in note
    assert VIOLIN not in note


@pytest.mark.parametrize("quote", [
    "Também estudo violino aos sábados. Faço terapia para o luto.",
    "Estudo violino e faço terapia para o luto.",
    "Estudo violino, faço terapia para o luto.",
])
def test_a_multi_topic_quote_is_not_permission_to_raise_its_other_subject(
    tmp_path: Path, quote: str,
) -> None:
    app = _app(tmp_path)
    unrelated = "I am in grief counseling."
    _claim(app, unrelated, quote)
    _claim(app, VIOLIN, "Também estudo violino aos sábados.")
    note = app.assemble(QUESTION, app.store.create_session())["note"] or ""
    assert unrelated not in note
    assert VIOLIN in note
