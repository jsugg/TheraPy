"""The memory note a text or voice turn actually receives."""

from pathlib import Path

import numpy as np
import pytest

from therapy.knowledge.context import ContextAssembler, replace_longitudinal_context
from therapy.knowledge.embeddings import EmbeddingMetadata
from therapy.knowledge.user_model import UserModel, fold_boundary_text
from therapy.memory import MemoryStore


class CrowdedEmbedder:
    """Even unrelated queries clear both retrieval floors, as in the field."""

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata("crowded", "v1", 2)

    def embed_query(self, text: str) -> np.ndarray:
        ceramics = "ceramic" in fold_boundary_text(text)
        return np.asarray([1.0, 0.0 if ceramics else 0.55], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed_query(text) for text in texts]


NEUTRAL = (
    "Bom dia",
    "Oi, tudo bem?",
    "Olá, boa noite",
    "Hello",
    "How are you?",
    "Good morning",
    "Buenos días",
    "Hola, ¿qué tal?",
    "Buenas tardes",
    "Quanto é dois mais dois?",
    "Como preparar arroz?",
    "Qual é a capital da França?",
    "What is two plus two?",
    "How do I cook rice?",
    "What is the capital of France?",
    "¿Cuánto es dos más dos?",
    "¿Cómo se cocina el arroz?",
    "¿Cuál es la capital de Francia?",
)
INVITED = (
    "Quero falar da minha aula de cerâmica",
    "I want to talk about my ceramics class",
    "Quiero hablar de mi clase de cerámica",
)


def _assembler(path: Path) -> ContextAssembler:
    store = MemoryStore(path)
    model = UserModel(path)
    model.add_user_statement("preference", "Give me one question at a time.")
    model.add_boundary("never_initiate", "private codeword")
    model.upsert_node("pattern", "Ceramics class starts today.", session_id="prior")
    episode = store.create_session()
    store.end_session(
        episode, "After a good morning, the user discussed a ceramics kiln."
    )
    return ContextAssembler(model, store, embedder=CrowdedEmbedder())


def test_neutral_turns_supply_no_unsolicited_event_in_either_channel(
    tmp_path: Path,
) -> None:
    assembler = _assembler(tmp_path)
    for topic in (
        "",
        *NEUTRAL,
        "Okay",
        "Sim, obrigada",
        "Sí, gracias",
        "Why are you speaking Spanish? Please speak Portuguese.",
        "Fale em português, por favor.",
        "Cambia la voz, por favor.",
        "That ceramics class already happened.",
        "A aula de cerâmica já passou.",
        "La clase de cerámica ya pasó.",
        "Stop bringing up ceramics.",
        "I am reading a new book.",
        "I want to talk about something else.",
        "Can we talk about astronomy?",
        "Quero falar sobre o trânsito.",
        "Quiero hablar del tráfico.",
    ):
        result = assembler.assemble(topic, "live")
        note = result["note"] or ""
        assert "Give me one question" in note, topic
        assert "Never initiate" in note, topic
        assert result["graph"]["walk_nodes"] == [], topic
        assert result["episodes"] == [], topic
        assert "ceramic" not in note.lower(), topic


@pytest.mark.parametrize("topic", INVITED)
def test_invited_topic_keeps_multilingual_recall_without_filling_spare_slots(
    tmp_path: Path, topic: str
) -> None:
    assembler = _assembler(tmp_path)
    assembler.model.upsert_node(
        "pattern", "Starts fencing tomorrow.", session_id="other"
    )
    other = assembler.store.create_session()
    assembler.store.end_session(other, "The user discussed fencing.")
    result = assembler.assemble(topic, "live")
    note = result["note"] or ""
    assert "Ceramics class" in note
    assert "ceramics kiln" in note
    assert "fencing" not in note
    assert result["episodes"][0]["started_at"][:10] in note


def test_new_topic_replaces_old_note_and_avoids_incidental_matches(
    tmp_path: Path,
) -> None:
    assembler = _assembler(tmp_path)
    assembler.model.upsert_node(
        "pattern", "My violin recital is with Alex.", session_id="prior"
    )
    old = assembler.assemble("The ceramics class is back.", "live")
    assert "Ceramics class" in (old["note"] or "")
    dialogue = [{"role": "user", "content": "First message"}]
    messages = replace_longitudinal_context(dialogue, old["note"])
    for topic in (
        "What book would Alex enjoy?",
        "Yes",
        "Hola",
        "I want to change the subject",
    ):
        turn = assembler.assemble(topic, "live")
        messages = replace_longitudinal_context(messages, turn["note"])
        assert dialogue[0] in messages
        assert "violin" not in str(messages)
        assert "ceramics" not in str(messages).lower()


def test_same_source_is_not_two_reasons_to_raise_one_event(tmp_path: Path) -> None:
    assembler = _assembler(tmp_path)
    session = assembler.store.create_session()
    assembler.model.upsert_node(
        "pattern",
        "Archery lesson starts today.",
        session_id=session,
        quotes=[{"text": "My archery class!", "turn_id": 7, "language": "en"}],
    )
    assembler.store.end_session(session, "The user discussed archery lessons.")
    result = assembler.assemble("Tell me about archery", "live")
    assert "Archery lesson" in (result["note"] or "")
    assert not result["episodes"]


def test_queued_reflection_is_not_triggered_by_a_shared_function_word(
    tmp_path: Path,
) -> None:
    assembler = _assembler(tmp_path)
    node_id = None
    for sid in ("one", "one", "two"):
        node_id = assembler.model.upsert_node(
            "pattern", "The user avoids fencing.", session_id=sid
        )
    assert node_id is not None
    assert assembler.model.propose(node_id)
    unrelated = assembler.assemble("What is the capital of France?", "live")
    assert unrelated["insight"] is None
    assert "fencing" not in (unrelated["note"] or "")
    assert assembler.assemble("Let's discuss fencing", "live")["insight"]


@pytest.mark.parametrize("graph_only", [True, False])
def test_explicit_recall_uses_only_the_layer_with_matching_history(
    tmp_path: Path, graph_only: bool
) -> None:
    assembler = _assembler(tmp_path)
    if graph_only:
        assembler.model.upsert_node(
            "pattern", "The recital was sold out.", session_id="recital"
        )
    else:
        session = assembler.store.create_session()
        assembler.store.end_session(session, "The recital was sold out.")
    for topic in (
        "What did we discuss about my recital?",
        "O que eu te contei sobre meu recital?",
        "¿Te acuerdas de mi recital?",
    ):
        note = assembler.assemble(topic, "live")["note"] or ""
        assert "recital" in note
        assert "ceramic" not in note.lower()


def test_request_for_last_session_returns_latest_permitted_summary(
    tmp_path: Path,
) -> None:
    assembler = _assembler(tmp_path)
    session = assembler.store.create_session()
    assembler.store.add_turn(session, "user", "text", "en", "Hello.")
    assembler.store.end_session(session, "The user discussed astronomy.")
    for topic in (
        "What did we discuss last time?",
        "Qual foi nossa última conversa?",
        "¿Qué hablamos la última vez?",
    ):
        note = assembler.assemble(topic, "live")["note"] or ""
        assert "discussed astronomy" in note
        assert "ceramic" not in note.lower()


def test_mixed_summary_cannot_restore_an_unrelated_story(tmp_path: Path) -> None:
    assembler = _assembler(tmp_path)
    session = assembler.store.create_session()
    assembler.store.end_session(
        session,
        "The user discussed astronomy. The assistant asked about ceramics again.",
    )
    note = assembler.assemble("Can we talk about astronomy?", "live")["note"] or ""
    assert "astronomy" in note
    assert "ceramics" not in note
    for topic in (
        "Speak Portuguese like last time.",
        "Let's speak English again.",
        "¿Hablas en español como la última vez?",
        "Fale em português como da última vez.",
    ):
        assert not assembler.assemble(topic, "live")["episodes"]


def test_repeated_summaries_need_a_matching_invited_subject(tmp_path: Path) -> None:
    class TranslatedSubject(CrowdedEmbedder):
        def embed_query(self, text: str) -> np.ndarray:
            if "vuelo" in text or "flight" in text:
                return np.asarray([0.8, 0.6], dtype=np.float32)
            if "hablar" in text:
                return np.asarray([0.8, 0.6], dtype=np.float32)
            return np.asarray([1.0, 0.0], dtype=np.float32)

    assembler = _assembler(tmp_path)
    assembler.embedder = TranslatedSubject()
    for subject in (
        "tennis",
        "books",
        "weather",
        "flight plans",
        "flight times",
        "flight delays",
    ):
        session = assembler.store.create_session()
        assembler.store.end_session(session, f"The user discussed {subject}.")
    for topic in ("What is two plus two?", "Quiero hablar de mi telescopio.", "Hola"):
        assert not assembler.assemble(topic, "live")["episodes"]
    recall = assembler.assemble("Quiero hablar de mi vuelo.", "live")
    assert len(recall["episodes"]) == 1
    assert "flight" in (recall["note"] or "")
    assert "ceramics" not in (recall["note"] or "")
    assembler.model.add_boundary("never_initiate", "flight")
    blocked = assembler.assemble("Quiero hablar de mi vuelo.", "live")
    assert "flight" not in (blocked["note"] or "")
    assert not blocked["episodes"]


def test_unrelated_numbers_and_ambiguous_words_do_not_summon_old_stories(
    tmp_path: Path,
) -> None:
    assembler = _assembler(tmp_path)
    episode = assembler.store.create_session()
    assembler.store.end_session(episode, "Had two hours of sleep after breakfast.")
    for topic in (
        "What is two plus two?",
        "The rest of the story",
        "Como preparar café?",
    ):
        assert not assembler.assemble(topic, "live")["episodes"]


def test_greeting_does_not_depend_on_semantic_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assembler = _assembler(tmp_path)

    def fail(_topic: str) -> np.ndarray:
        pytest.fail(
            "a greeting should retrieve standing instructions without embedding"
        )

    monkeypatch.setattr(assembler.embedder, "embed_query", fail)
    for topic in NEUTRAL[:9]:
        assert "Give me one question" in (
            assembler.assemble(topic, "live")["note"] or ""
        )


@pytest.mark.parametrize("question", [
    "What do you remember about me?",
    "O que você lembra de mim?",
    "O que você aprendeu sobre mim ao longo do tempo?",
    "¿Qué recuerdas de mí?",
])
def test_personal_memory_overview_can_recall_unconfirmed_details_only_when_invited(
    tmp_path: Path, question: str,
) -> None:
    assembler = _assembler(tmp_path)
    for kind, statement in (
        ("identity_fact", "I am a gardener."),
        ("strength", "I am patient with seedlings."),
        ("value", "I value time outdoors."),
    ):
        assembler.model.upsert_node(kind, statement, session_id="prior")
    assembler.model.upsert_node("identity_fact", "Confidential detail.", session_id="prior", never_initiate=True)
    assembler.model.upsert_node("value", "I value the private codeword.", session_id="prior")

    result = assembler.assemble(question, "live")
    note = result["note"] or ""
    assert note.count("(observation)") == 2
    assert "Give me one question" in note
    assert "Confidential" not in note
    assert "private codeword" not in note
    assert "ceramic" not in note.lower()
    assert not result["episodes"]
    for other in (
        "How does your memory work?", "What do you remember about me and my ceramics class?",
        "O que você lembra de mim? Não quero falar disso.", "Hola",
    ):
        followup = assembler.assemble(other, "live")
        assert not any(
            n["type"] in {"identity_fact", "strength", "value"} for n in followup["graph"]["walk_nodes"]
        )


@pytest.mark.parametrize("question", [
    "E aí, Luna! Tudo bem? Me conta, tô testando aqui. O que você lembra de mim?",
    "oi luna tudo bem o que voce lembra de mim",
    "Hey Nico, how are you? What do you remember about me?",
    "Hola, Luna, ¿qué tal? Cuéntame, ¿qué recuerdas de mí?",
])
def test_spoken_overview_uses_personal_evidence_instead_of_old_greetings(
    tmp_path: Path, question: str,
) -> None:
    assembler = _assembler(tmp_path)
    assembler.model.upsert_node("identity_fact", "I restore old clocks.", session_id="prior")
    assembler.model.upsert_node("goal", "Private goal.", session_id="prior", never_initiate=True)
    sid = assembler.store.create_session()
    assembler.store.end_session(sid, "Nico and Luna asked about energy at the start of the day.")
    result = assembler.assemble(question, "live")
    note = result["note"] or ""
    assert "(observation) I restore old clocks." in note
    assert "Private goal" not in note
    assert "energy" not in note
    assert not result["episodes"]


@pytest.mark.parametrize("message", [
    "Translate this. What do you remember about me?",
    "She asked, what do you remember about me?",
    "Don't answer. What do you remember about me?",
    "Nico, não quero falar disso. O que você lembra de mim?",
    "Hola, ¿qué recuerdas de mí? Solo sobre el trabajo.",
    "Oi, Nico, beleza? Tudo bem?",
])
def test_speech_preamble_does_not_grant_broad_recall(tmp_path: Path, message: str) -> None:
    assembler = _assembler(tmp_path)
    assembler.model.upsert_node("identity_fact", "I restore old clocks.", session_id="prior")
    sid = assembler.store.create_session()
    assembler.store.end_session(sid, "Nico asked about energy.")
    note = assembler.assemble(message, "live")["note"] or ""
    assert "old clocks" not in note
    assert "energy" not in note


def test_personal_memory_overview_excludes_snoozed_and_dismissed_proposals(tmp_path: Path) -> None:
    assembler = _assembler(tmp_path)
    node_id = None
    for sid in ("one", "one", "two"):
        node_id = assembler.model.upsert_node("goal", "Resume fencing lessons.", session_id=sid)
    assert node_id is not None
    assert assembler.model.propose(node_id)
    assembler.insights.sync_proposals()
    [proposal] = assembler.insights.list(state="queued")
    assert assembler.insights.snooze(proposal["id"], days=2)
    for state in ("snoozed", "dismissed"):
        if state == "dismissed":
            assert assembler.insights.dismiss(proposal["id"])
        note = assembler.assemble("What do you remember about me?", "live")["note"] or ""
        assert "fencing" not in note
        assert "Give me one question" in note


def test_personal_memory_overview_keeps_a_value_after_save(tmp_path: Path) -> None:
    assembler = _assembler(tmp_path)
    statement = "I value time outdoors."
    node_id = assembler.model.upsert_node("value", statement, session_id="older")
    assert node_id is not None
    question = "What do you remember about me?"
    before = assembler.assemble(question, "live")["note"] or ""
    assert f"(observation) {statement}" in before
    assert assembler.model.review_observation("node", node_id, "confirmed", statement)
    after = assembler.assemble(question, "live")["note"] or ""
    assert f"(confirmed) {statement}" in after


def test_greeting_the_assistant_by_name_is_not_a_request_for_history(tmp_path: Path) -> None:
    assembler = _assembler(tmp_path)
    sid = assembler.store.create_session()
    assembler.store.end_session(sid, "Luna and Nico discussed a difficult meeting.")
    for greeting in ("Oi, Luna, tudo bem?", "Hello Nico!", "Hola, Luna, ¿qué tal?"):
        result = assembler.assemble(greeting, "live")
        assert not result["episodes"], greeting
        assert "meeting" not in (result["note"] or "")
