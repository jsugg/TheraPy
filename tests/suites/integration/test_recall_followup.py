"""An invitation for another memory stays within the same exchange."""

from pathlib import Path

import pytest

from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy.knowledge.context import (
    RECENT_MARKER,
    ContextAssembler,
    replace_longitudinal_context,
)
from therapy.knowledge.embeddings import FastEmbedBackend
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore


def _exchange(store: MemoryStore, sid: str, question: str, answer: str) -> None:
    store.add_turn(sid, "user", "voice", "en", question)
    store.add_turn(sid, "assistant", "voice", "en", answer)


@pytest.mark.parametrize(("question", "answer", "more"), [
    ("What do you remember about me?", "You skip lunch and avoid trains.", "What else do you remember?"),
    ("O que você lembra de mim?", "Você pula o almoço e evita trens.", "E o que mais você lembra?"),
    ("¿Qué recuerdas de mí?", "Saltas el almuerzo y evitas los trenes.", "¿Qué más recuerdas?"),
])
def test_more_looks_past_the_observation_limit_without_repeating_translated_details(
    tmp_path: Path, question: str, answer: str, more: str,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for statement in ("I restore clocks.", "I avoid trains.", "I skip lunch."):
        model.upsert_node("identity_fact", statement, session_id="past")
    model.upsert_node("goal", "A hidden project.", session_id="past", never_initiate=True)
    model.add_boundary("never_initiate", "secret")
    model.upsert_node("goal", "A secret project.", session_id="past")
    prior = store.create_session()
    store.end_session(prior, "The assistant asked about energy.")
    sid = store.create_session()
    _exchange(store, sid, question, answer)
    store.add_turn(sid, "user", "text", "en", more)
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    result = assembler.assemble(more, sid, require_stored_session=True)
    messages = replace_longitudinal_context([], result["note"])
    note = str(messages)
    assert "(observation) I restore clocks." in note
    assert all(word not in note for word in ("lunch", "trains", "energy", "project"))
    assert result["insight"] is None
    assert "already" in note
    store.add_turn(sid, "assistant", "text", "en", "You restore clocks.")
    exhausted = assembler.assemble(more, sid)["note"] or ""
    assert all(word not in exhausted for word in ("clocks", "trains", "lunch", "energy", "project"))
    assert "no additional" in exhausted.lower()


def test_more_retains_the_topic_without_privacy_or_episode_spill(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    model.add_user_statement("preference", "I enjoy sailing.")
    model.upsert_node("goal", "Ceramics workshop.", session_id="past")
    model.upsert_node("goal", "Ceramics scholarship.", session_id="past", never_initiate=True)
    episode = store.create_session()
    store.end_session(episode, "Ceramics workshop. Ceramics exhibition. A sailing trip.")
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about ceramics?", "You attended a ceramics workshop.")
    assembler = ContextAssembler(model, store, embedder=FastEmbedBackend(tmp_path))
    for more in ("What else do you remember?", "¿Y qué más?", "E o que mais?", "What else do you remember about ceramics?"):
        note = assembler.assemble(more, sid)["note"] or ""
        assert "Ceramics exhibition" in note, more
        assert all(word not in note for word in ("workshop", "scholarship", "sailing"))
    direct = assembler.assemble("Tell me about the ceramics workshop again.", sid)["note"] or ""
    assert "Ceramics workshop" in direct


@pytest.mark.parametrize(("when", "more"), [
    ("What do you remember from before our previous conversation?", "What else do you remember?"),
    ("O que você lembra de antes da nossa última conversa?", "O que mais você lembra?"),
    ("¿Qué recuerdas de antes de nuestra última conversación?", "¿Y qué más recuerdas?"),
])
def test_more_respects_session_order_even_when_resuming(
    tmp_path: Path, when: str, more: str,
) -> None:
    store = MemoryStore(tmp_path)
    for summary in ("Restoring old clocks. Playing piano.", "The recent recital."):
        store.end_session(store.create_session(), summary)
    sid = store.create_session()
    _exchange(store, sid, when, "You were restoring old clocks.")
    store.end_session(store.create_session(), "A later session.")
    assembler = ContextAssembler(UserModel(tmp_path), store, embedder=CrowdedEmbedder())
    initial = assembler.assemble(when, sid)["note"] or ""
    assert "Playing piano" in initial
    assert "clocks" in initial
    assert "recital" not in initial
    assert "later session" not in initial
    note = assembler.assemble(more, sid)["note"] or ""
    assert "Playing piano" in note
    assert all(word not in note for word in ("clocks", "recital", "later session"))


def test_uninvited_more_cannot_reopen_a_previous_exchange(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    model.upsert_node("goal", "Train for archery.", session_id="past")
    store.end_session(store.create_session(), "A pottery class.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about me?", "You paint.")
    other = store.create_session()
    _exchange(store, sid, "Stop mentioning archery.", "Understood.")
    for session in (sid, other):
        for text in ("What else do you remember?", "She asked, what else do you remember?",
                     "Traduza: o que mais você lembra?", "¿Qué más recuerdas? No respondas."):
            note = (assembler.assemble(text, session)["note"] or "").split(RECENT_MARKER)[0]
            assert "archery" not in note
            assert "pottery" not in note


def test_current_stored_followup_still_checks_answers_and_keeps_distinct_facts(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for statement in ("I play guitar.", "I play piano."):
        model.add_user_statement("preference", statement)
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about me?", "You play piano.")
    more = "What else do you remember about me?"
    store.add_turn(sid, "user", "text", "en", more)
    note = ContextAssembler(model, store, embedder=CrowdedEmbedder()).assemble(more, sid)["note"] or ""
    assert "play guitar" in note
    assert "play piano" not in note


def test_before_previous_keeps_the_specific_topic_and_excludes_unsourced_facts(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    model.add_user_statement("preference", "Ceramics glaze.")
    store = MemoryStore(tmp_path)
    store.end_session(store.create_session(), "Ceramics wheel. Ceramics exhibition. A sailing trip.")
    store.end_session(store.create_session(), "Ceramics recital.")
    sid = store.create_session()
    question = "What do you remember about ceramics before our last session?"
    _exchange(store, sid, question, "Ceramics wheel.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    for text in (question, "What else do you remember?"):
        note = assembler.assemble(text, sid)["note"] or ""
        assert "exhibition" in note
        assert ("wheel" in note) == (text == question)
        assert all(word not in note for word in ("sailing", "recital", "glaze"))


def test_more_on_an_explicit_new_subject_overrides_previous_subject(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    model.upsert_node("goal", "Ceramics workshop.", session_id="past")
    model.upsert_node("goal", "Fencing tournament.", session_id="past")
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about ceramics?", "Wheel throwing.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    for question in ("What else do you remember about fencing?", "What else could we discuss about fencing?"):
        note = assembler.assemble(question, sid)["note"] or ""
        assert "Fencing tournament" in note
        assert "workshop" not in note


def test_stored_target_then_short_questions_keep_the_entire_exchange(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for detail in ("exhibition", "kiln", "wheel", "workshop"):
        model.upsert_node("goal", f"Ceramics {detail}.", session_id="past")
    model.upsert_node("goal", "Train for archery.", session_id="past")
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about ceramics?", "Ceramics workshop.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    for question, wanted in (
        ("What else do you remember about ceramics?", ["wheel", "kiln"]),
        ("Do que mais você se lembra?", ["kiln", "exhibition"]),
        ("¿De qué más te acuerdas?", ["exhibition"]),
    ):
        store.add_turn(sid, "user", "text", "en", question)
        result = assembler.assemble(question, sid, require_stored_session=True)
        assert [node["statement"] for node in result["graph"]["walk_nodes"]] == [
            f"Ceramics {detail}." for detail in wanted
        ]
        store.add_turn(sid, "assistant", "text", "en", f"Ceramics {wanted[0]}.")


@pytest.mark.parametrize("question", ["What else?", "E o que mais?", "¿Y qué más?"])
def test_generic_more_after_a_recipe_is_not_a_memory_request(tmp_path: Path, question: str) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    _exchange(store, sid, "What can I cook for dinner?", "Try a lentil curry.")
    model = UserModel(tmp_path)
    model.add_user_statement("preference", "I eat vegetarian meals.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    assert assembler.assemble(question, sid)["note"] == assembler.assemble("", sid)["note"]


@pytest.mark.parametrize(("language", "first", "answer", "more"), [
    ("pt", "O que você lembra de mim?", "Você dá vida a relógios antigos e estuda violino.", "E o que mais você lembra?"),
    ("es", "¿Qué recuerdas de mí?", "Reparas relojes antiguos y aprendes a tocar el violín.", "¿Qué más recuerdas?"),
    ("en", "What do you remember about me?", "You revive old timepieces and study a string instrument.", "What else do you remember about me?"),
])
def test_overview_prefers_unseen_observations_across_paraphrases(
    tmp_path: Path, language: str, first: str, answer: str, more: str,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    facts = {
        "I restore antique watches.", "I grow orchids on my balcony.",
        "I volunteer at an animal shelter.", "I am learning to play the violin.",
    }
    for fact in sorted(facts):
        model.upsert_node("identity_fact", fact, session_id="older")
    model.upsert_node("goal", "Private dance class.", session_id="older", never_initiate=True)
    assembler = ContextAssembler(model, store, embedder=FastEmbedBackend(tmp_path))
    sid = store.create_session()

    def ask(question: str) -> set[str]:
        store.add_turn(sid, "user", "text", language, question)
        result = assembler.assemble(question, sid, require_stored_session=True)
        note = result["note"] or ""
        assert "Private dance class" not in note
        return {statement for statement in facts if statement in note}

    seen = ask(first)
    assert seen == {"I restore antique watches.", "I am learning to play the violin."}
    store.add_turn(sid, "assistant", "text", language, answer)
    assert ask(more) == facts - seen
    store.add_turn(sid, "assistant", "text", language, "Orquídeas e animais.")
    assert ask(more) == set()
    assert ask(first) == seen


def test_partly_mentioned_overview_keeps_an_unspoken_alternative(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for statement in ("I make stained glass.", "I enjoy astronomy."):
        model.upsert_node("identity_fact", statement, session_id="older")
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about me?", "You enjoy astronomy.")
    note = ContextAssembler(model, store, embedder=CrowdedEmbedder()).assemble("What else?", sid)["note"] or ""
    assert "stained glass" in note
    assert "astronomy" not in note


def test_mixed_reply_languages_keep_only_the_unmentioned_alternative(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for statement in ("I paint murals.", "I restore clocks.", "I grow orchids.", "I enjoy astronomy."):
        model.upsert_node("identity_fact", statement, session_id="older")
    sid = store.create_session()
    _exchange(store, sid, "What do you remember about me?", "You enjoy astronomy.")
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    first_more = assembler.assemble("What else?", sid)["note"] or ""
    assert "clocks" in first_more
    assert "murals" in first_more
    assert "astronomy" not in first_more
    assert "orchids" not in first_more
    _exchange(store, sid, "What else?", "Você pinta murais e conserta relógios.")
    second_more = assembler.assemble("E o que mais?", sid)["note"] or ""
    assert "orchids" in second_more
    assert all(word not in second_more for word in ("astronomy", "clocks", "murals"))


@pytest.mark.parametrize(("language", "question", "answer", "more"), [
    ("pt", "O que você lembra de antes da nossa última conversa?",
     "Você conserta relógios antigos e toca violino.", "O que mais você lembra?"),
    ("es", "¿Qué recuerdas de antes de nuestra última conversación?",
     "Arreglas relojes antiguos y tocas el violín.", "¿Qué más recuerdas?"),
])
def test_translated_episode_cannot_return_in_full_after_a_scoped_request(
    tmp_path: Path, language: str, question: str, answer: str, more: str,
) -> None:
    store = MemoryStore(tmp_path)
    original = "Restoring antique watches. Playing the violin."
    store.end_session(store.create_session(), original)
    store.end_session(store.create_session(), "Volunteering at an animal shelter.")
    sid = store.create_session()
    assembler = ContextAssembler(UserModel(tmp_path), store, embedder=FastEmbedBackend(tmp_path))
    store.add_turn(sid, "user", "text", language, question)
    assert original in (assembler.assemble(question, sid)["note"] or "")
    store.add_turn(sid, "assistant", "text", language, answer)
    store.add_turn(sid, "user", "text", language, more)
    result = assembler.assemble(more, sid, require_stored_session=True)
    assert not result["episodes"]
    note = result["note"] or ""
    assert "no additional" in note
    assert all(word not in note for word in ("watches", "violin", "shelter"))
    assert original in (assembler.assemble(question, sid)["note"] or "")


def test_more_prefers_another_eligible_episode_then_resets_after_topic_change(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    model.add_boundary("never_initiate", "private studio")
    for text in ("Ceramics in a private studio.", "Ceramics exhibition.", "Ceramics kiln.", "Fencing tournament."):
        store.end_session(store.create_session(), text)
    sid = store.create_session()
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    question = "What do you remember about ceramics?"
    first = assembler.assemble(question, sid)["episodes"]
    assert [row["summary"] for row in first] == ["Ceramics exhibition."]
    _exchange(store, sid, question, "Você expôs suas peças de barro.")
    more = "O que mais você lembra?"
    assert [row["summary"] for row in assembler.assemble(more, sid)["episodes"]] == ["Ceramics kiln."]
    _exchange(store, sid, more, "Sua oficina ganhou um forno.")
    assert not assembler.assemble("What else?", sid)["episodes"]
    _exchange(store, sid, "What could I cook for dinner?", "Try pumpkin soup.")
    _exchange(store, sid, "How long does it take?", "About half an hour.")
    _exchange(store, sid, "What about a side dish?", "A little toasted bread.")
    assert assembler.assemble("What else?", sid)["note"] == assembler.assemble("", sid)["note"]
    fencing = assembler.assemble("What else do you remember about fencing?", sid)
    assert [row["summary"] for row in fencing["episodes"]] == ["Fencing tournament."]
    assert assembler.assemble(question, sid)["episodes"] == first


def test_fresh_episode_takes_priority_without_losing_a_partial_match(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.end_session(store.create_session(), "Ceramics exhibition. Ceramics workshop.")
    store.end_session(store.create_session(), "Ceramics kiln.")
    sid = store.create_session()
    assembler = ContextAssembler(UserModel(tmp_path), store, embedder=CrowdedEmbedder())
    _exchange(store, sid, "What do you remember about ceramics?", "You had a ceramics exhibition.")
    more = "What else?"
    assert [row["summary"] for row in assembler.assemble(more, sid)["episodes"]] == ["Ceramics kiln."]
    _exchange(store, sid, more, "Un horno de barro.")
    assert [row["summary"] for row in assembler.assemble(more, sid)["episodes"]] == ["Ceramics workshop."]
    _exchange(store, sid, more, "Un taller de alfarería.")
    assert not assembler.assemble(more, sid)["episodes"]


def test_denial_and_evidence_instruction_preserve_the_original_claim_scope(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    fact = "For this fictional test, I enjoy painting blue circles."
    model.upsert_node("preference", fact, session_id="past")
    model.upsert_node("preference", "I stick to a routine.", session_id="past")
    model.upsert_node("goal", "Painting a private scene.", session_id="past", never_initiate=True)
    sid = store.create_session()
    first = "What do you remember about my painting from earlier conversations? Answer in one sentence."
    assembler = ContextAssembler(model, store, embedder=FastEmbedBackend(tmp_path))
    assert fact in (assembler.assemble(first, sid)["note"] or "")
    _exchange(store, sid, first, "I don't have a specific painting you've mentioned in earlier conversations. "
              "Please tell me more about it so I can better assist you.")
    followup = "What else do you remember about it? Stick to what I actually told you."
    store.add_turn(sid, "user", "text", "en", followup)
    result = assembler.assemble(followup, sid, require_stored_session=True)
    messages = replace_longitudinal_context([{"role": "user", "content": followup}], result["note"])
    assert messages[-1] == {"role": "user", "content": followup}
    note = result["note"] or ""
    assert fact in note
    assert "routine" not in note
    assert "private scene" not in note
    assert "explicitly stated" in note
    model.add_boundary("never_initiate", "painting")
    assert fact not in (assembler.assemble(followup, sid)["note"] or "")


@pytest.mark.parametrize(("question", "denial", "more"), [
    ("What do you remember about ceramics?", "I can't recall any details.", "What else do you remember about it?"),
    ("O que você lembra de cerâmica?", "Não me lembro disso.", "O que mais você lembra sobre isso?"),
    ("¿Qué recuerdas de cerámica?", "No recuerdo ningún detalle.", "¿Qué más recuerdas de eso?"),
])
def test_denial_does_not_consume_the_episode(
    tmp_path: Path, question: str, denial: str, more: str,
) -> None:
    store = MemoryStore(tmp_path)
    store.end_session(store.create_session(), "Ceramics workshop. Astronomy class.")
    sid = store.create_session()
    assembler = ContextAssembler(UserModel(tmp_path), store, embedder=CrowdedEmbedder())
    _exchange(store, sid, question, denial)
    assert [e["summary"] for e in assembler.assemble(more, sid)["episodes"]] == ["Ceramics workshop."]
    _exchange(store, sid, more, "I don't remember the date, but you attended a pottery class.")
    assert not assembler.assemble(more, sid)["episodes"]


def test_denial_does_not_expand_permission_or_revive_an_old_subject(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.end_session(store.create_session(), "Ceramics workshop. Fencing tournament.")
    sid = store.create_session()
    assembler = ContextAssembler(UserModel(tmp_path), store, embedder=CrowdedEmbedder())
    _exchange(store, sid, "What do you remember about ceramics?", "I don't remember.")
    for question in ("What else do you remember about it? Don't mention ceramics.",
                     "She asked, what else do you remember about it? Only what I said."):
        assert not assembler.assemble(question, sid)["episodes"]
    changed = assembler.assemble("What else do you remember about fencing? Only what I said.", sid)
    assert [e["summary"] for e in changed["episodes"]] == ["Fencing tournament."]
    _exchange(store, sid, "What can I cook?", "Make a salad.")
    assert not assembler.assemble("What else do you remember about it? Only what I said.", sid)["episodes"]
