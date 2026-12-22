"""Historical context received by the model for a specific recall request."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy.knowledge.context import (
    RECENT_MARKER,
    ContextAssembler,
    replace_longitudinal_context,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore


@pytest.fixture
def app(tmp_path: Path) -> ContextAssembler:
    return ContextAssembler(
        UserModel(tmp_path), MemoryStore(tmp_path), embedder=CrowdedEmbedder()
    )


def prompt(app: ContextAssembler, question: str, sid: str) -> str:
    result = app.assemble(question, sid)
    return str(replace_longitudinal_context([], result["note"]))


@pytest.mark.parametrize("summary", [None, "Private studio visit.", "Ceramics class."])
def test_last_conversation_never_substitutes_a_different_session(
    app: ContextAssembler,
    summary: str | None,
) -> None:
    app.model.add_boundary("never_initiate", "private studio")
    app.model.add_user_statement("goal", "Complete a triathlon.")
    app.store.end_session(app.store.create_session(), "A much older recital.")
    app.store.end_session(app.store.create_session(), summary)
    current = app.store.create_session()
    app.store.end_session(app.store.create_session(), "A later archery class.")
    note = prompt(app, "What did we discuss last time?", current)
    assert "archery" not in note
    assert "recital" not in note
    assert "triathlon" not in note
    assert ("Ceramics" in note) == (summary == "Ceramics class.")
    if summary != "Ceramics class.":
        assert "ask for a clue" in note


@pytest.mark.parametrize(
    "question",
    [
        "What did we discuss last week?",
        "O que falamos na semana passada?",
        "¿Qué hablamos la semana pasada?",
    ],
)
def test_calendar_window_carries_over_to_more(
    app: ContextAssembler, question: str
) -> None:
    now = datetime.now(UTC)
    previous = now - timedelta(days=now.weekday() + 2)
    old = app.store.create_session()
    app.store.end_session(old, "An astronomy class. A violin concert.")
    with sqlite3.connect(app.store.db_path) as db:
        db.execute(
            "UPDATE sessions SET started_at=? WHERE id=?", (previous.isoformat(), old)
        )
        db.commit()
    app.store.end_session(app.store.create_session(), "A recent recital.")
    current = app.store.create_session()
    first = prompt(app, question, current)
    assert "astronomy" in first
    assert "recital" not in first
    app.store.add_turn(current, "user", "text", "en", question)
    app.store.add_turn(
        current, "assistant", "voice", "en", "You took an astronomy class."
    )
    second = prompt(app, "What else?", current)
    assert "violin" in second
    assert "astronomy" not in second
    assert "recital" not in second


@pytest.mark.parametrize(
    "question",
    [
        "Translate: do you remember my fencing lessons?",
        "Traduza: você lembra das minhas aulas de esgrima?",
        "Ella preguntó: ¿recuerdas mis clases de esgrima?",
        "Can you access my personal memories?",
    ],
)
def test_quoted_and_access_questions_do_not_invite_topical_recall(
    app: ContextAssembler,
    question: str,
) -> None:
    text = "My personal memories include fencing lessons and esgrima."
    app.model.upsert_node("goal", text, session_id="older")
    app.model.add_user_statement("preference", "I like jasmine tea.")
    app.store.end_session(app.store.create_session(), text)
    note = prompt(app, question, app.store.create_session())
    assert text not in note
    assert "jasmine" not in note


def test_snoozed_or_dismissed_proposal_stays_out_of_topical_note(
    app: ContextAssembler,
) -> None:
    for sid in ("one", "one", "two"):
        node = app.model.upsert_node("goal", "Resume fencing lessons.", session_id=sid)
    assert node is not None
    assert app.model.propose(node)
    app.insights.sync_proposals()
    [proposal] = app.insights.list(state="queued")
    assert app.insights.snooze(proposal["id"], days=2)
    current = app.store.create_session()
    assert "fencing" not in prompt(app, "Tell me about fencing.", current)
    assert app.insights.dismiss(proposal["id"])
    assert "fencing" not in prompt(app, "Tell me about fencing.", current)


def test_specific_topic_more_advances_after_opaque_paraphrase(
    app: ContextAssembler,
) -> None:
    for detail in ("exhibition", "kiln", "wheel"):
        app.model.upsert_node("goal", f"Ceramics {detail}.", session_id="past")
    sid = app.store.create_session()
    question = "What do you remember about ceramics?"
    first = prompt(app, question, sid)
    assert "kiln" in first
    assert "wheel" in first
    app.store.add_turn(sid, "user", "text", "en", question)
    app.store.add_turn(sid, "assistant", "voice", "pt", "Você usa um torno e um forno.")
    note = prompt(app, "What else?", sid)
    assert "exhibition" in note
    assert "wheel" not in note
    assert "kiln" not in note


def test_assistant_question_is_not_a_user_fact(app: ContextAssembler) -> None:
    summary = (
        "Luna asked about a ceramics exhibition. The user discussed a ceramics kiln."
    )
    app.store.end_session(app.store.create_session(), summary)
    note = prompt(
        app, "What did I tell you about ceramics?", app.store.create_session()
    )
    assert "kiln" in note
    assert "exhibition" not in note


@pytest.mark.parametrize("decision", ["rejected", "edited"])
def test_old_summary_cannot_override_owner_decision(
    app: ContextAssembler, decision: str
) -> None:
    old = app.store.create_session()
    text = "I plan to resume fencing."
    turn = app.store.add_turn(old, "user", "text", "en", text)
    node = app.model.upsert_node(
        "goal",
        text,
        session_id=old,
        quotes=[{"text": text, "turn_id": turn, "language": "en"}],
    )
    assert node is not None
    app.store.end_session(old, "The user plans to resume fencing this summer.")
    if decision == "edited":
        assert app.model.edit_node(node, statement="Fencing is over.")
    else:
        assert app.model.review_observation("node", node, "rejected", text)
    note = prompt(
        app, "What do you remember about fencing?", app.store.create_session()
    )
    assert "resume fencing" not in note
    assert ("Fencing is over" in note) == (decision == "edited")


def test_restricted_trace_distinguishes_selected_and_excluded_sources(
    app: ContextAssembler,
) -> None:
    from therapy.knowledge.context import RecallTrace

    hidden = app.store.create_session()
    app.store.end_session(hidden, "A private ceramics kiln.")
    app.model.add_boundary("never_initiate", "private")
    allowed = app.store.create_session()
    app.store.end_session(allowed, "A ceramics exhibition.")
    sid = app.store.create_session()
    trace = RecallTrace()
    result = app.assemble("Tell me about ceramics.", sid, trace=trace)
    assert "exhibition" in str(replace_longitudinal_context([], result["note"]))
    assert trace.outcome == "selected"
    assert trace.episodes == (allowed,)
    assert trace.excluded["episode.boundary"] == 1
    assert "ceramics" not in repr(trace)
    assert hidden not in repr(trace)
    app.assemble("Hello", sid, trace=trace)
    assert trace.outcome == "empty"
    assert not trace.episodes
    assert not trace.excluded


def test_dated_topic_uses_only_verified_owner_evidence(app: ContextAssembler) -> None:
    old = app.store.create_session()
    claim = "A ceramics exhibition."
    turn = app.store.add_turn(old, "user", "text", "en", claim)
    app.model.upsert_node(
        "goal",
        claim,
        session_id=old,
        quotes=[{"text": claim, "language": "en", "turn_id": turn}],
    )
    app.store.end_session(old)
    recent = app.store.create_session()
    app.store.end_session(recent, "Ceramics workshop.")
    app.model.add_user_statement("preference", "Ceramics glaze.")
    sid = app.store.create_session()
    note = prompt(
        app, "What do you remember about ceramics before our previous session?", sid
    )
    assert claim in note
    assert "workshop" not in note
    assert "glaze" not in note


def test_paused_source_cannot_return_through_a_summary(app: ContextAssembler) -> None:
    old = app.store.create_session()
    for source in (old, old, "other"):
        claim = app.model.upsert_node(
            "goal", "Resume fencing lessons.", session_id=source
        )
    assert claim is not None
    assert app.model.propose(claim)
    app.insights.sync_proposals()
    [proposal] = app.insights.list(state="queued")
    app.store.end_session(old, "The user plans to take up fencing.")
    assert app.insights.snooze(proposal["id"], days=1)
    current = app.store.create_session()
    assert "fencing" not in prompt(app, "Tell me about fencing.", current)
    assert app.insights.dismiss(proposal["id"])
    assert "fencing" not in prompt(app, "Tell me about fencing.", current)


def test_calendar_date_is_local_to_the_owner(app: ContextAssembler) -> None:
    old = app.store.create_session()
    app.store.end_session(old, "The astronomy class.")
    with sqlite3.connect(app.store.db_path) as db:
        db.execute(
            "UPDATE sessions SET started_at='2025-11-02T01:30:00+00:00' WHERE id=?",
            (old,),
        )
        db.execute("UPDATE proactivity_settings SET timezone='America/Sao_Paulo'")
    current = app.store.create_session()
    note = prompt(app, "What did we discuss on 2025-11-01?", current)
    assert "[2025-11-01] The astronomy class." in note
    assert "astronomy" not in prompt(app, "What did we discuss on 2025-11-02?", current)


def test_correction_does_not_echo_a_standing_plan(app: ContextAssembler) -> None:
    app.model.add_user_statement("goal", "Attend the recital tomorrow.")
    app.model.add_user_statement("preference", "Speak calmly.")
    note = prompt(app, "The recital already happened.", app.store.create_session())
    assert "Speak calmly" in note
    assert "recital tomorrow" not in note


def test_trace_records_clipping_without_exporting_note(app: ContextAssembler) -> None:
    from therapy.knowledge.context import ContextBudget, RecallTrace

    app.budget = ContextBudget(max_tokens=100)
    source = app.store.create_session()
    app.store.end_session(source, "Ceramics " + "glaze " * 120 + "class.")
    trace = RecallTrace()
    result = app.assemble(
        "Tell me about ceramics", app.store.create_session(), trace=trace
    )
    assert "Context clipped" in str(replace_longitudinal_context([], result["note"]))
    assert trace.episodes == (source,)
    assert trace.clipped
    assert not trace.rendered_episodes
    assert "glaze" not in repr(trace)


@pytest.mark.parametrize("action", ["snooze", "dismiss", "conversational"])
def test_pausing_a_reflection_invalidates_prepared_context(
    app: ContextAssembler,
    action: str,
) -> None:
    from therapy.database import owner_memory_revision

    for sid in ("one", "one", "two"):
        claim = app.model.upsert_node("goal", "Resume fencing lessons.", session_id=sid)
    assert claim is not None
    assert app.model.propose(claim)
    app.insights.sync_proposals()
    [proposal] = app.insights.list(state="queued")
    assert app.insights.next_for_topic("fencing", "active") is not None
    with sqlite3.connect(app.store.db_path) as db:
        before = owner_memory_revision(db)
        if action == "snooze":
            assert app.insights.snooze(proposal["id"])
        elif action == "dismiss":
            assert app.insights.dismiss(proposal["id"])
        else:
            assert app.insights.resolve_conversational("active", "Not now") is not None
        after = owner_memory_revision(db)
        assert before != after
        assert not app.insights.snooze(proposal["id"])
        assert owner_memory_revision(db) == after


def test_pause_while_assembling_drops_graph_summary_and_reflection(
    app: ContextAssembler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.knowledge.context import RecallTrace

    old = app.store.create_session()
    for source in (old, old, "other"):
        claim = app.model.upsert_node(
            "goal", "Resume fencing lessons.", session_id=source
        )
    assert claim is not None
    assert app.model.propose(claim)
    app.insights.sync_proposals()
    [proposal] = app.insights.list(state="queued")
    app.store.end_session(old, "The user plans to take up fencing.")

    def pause(*args: object, **kwargs: object) -> str:
        assert app.insights.snooze(proposal["id"])
        return ""

    monkeypatch.setattr(app.research, "grounding_context", pause)
    trace = RecallTrace()
    result = app.assemble(
        "Tell me about fencing.", app.store.create_session(), trace=trace
    )
    assert app.insights.list(state="snoozed")
    assert "fencing" not in str(replace_longitudinal_context([], result["note"]))
    assert trace.outcome == "revoked"


def test_equal_dates_preserve_known_order_without_claiming_an_event_date(
    app: ContextAssembler,
) -> None:
    app.store.end_session(
        app.store.create_session(), "A pottery wheel. A painting class."
    )
    app.store.end_session(app.store.create_session(), "A recital.")
    sid = app.store.create_session()
    with sqlite3.connect(app.store.db_path) as db:
        db.execute("UPDATE sessions SET started_at='2026-01-15T10:30:00+00:00'")
    question = "¿Qué recuerdas de antes de nuestra última conversación?"
    first = prompt(app, question, sid)
    assert "pottery" in first
    app.store.add_turn(sid, "user", "text", "es", question)
    app.store.add_turn(sid, "assistant", "voice", "es", "A pottery wheel.")
    second = prompt(app, "¿Y qué más?", sid)
    assert "painting" in second
    for note in (first, second):
        assert "recital" not in note
        assert "before the immediately preceding conversation" in note
        assert "same date" in note
        assert "event date" in note
    assert "recap an earlier topic" in second


@pytest.mark.parametrize(
    "question",
    [
        "What helps me during Pilates?",
        "O que me ajuda no Pilates?",
        "¿Qué me ayuda con el Pilates?",
    ],
)
def test_help_questions_select_the_activity_and_its_confirmed_relationship(
    app: ContextAssembler,
    question: str,
) -> None:
    activity = app.model.add_user_statement("pattern", "Pilates practice.")
    strategy = app.model.add_user_statement("strategy", "A slower pace.")
    assert activity is not None
    assert strategy is not None
    app.model.add_user_edge(activity, strategy, "supports", "Relieves tension.")
    app.model.add_user_statement("pattern", "Ayuda con los estudios.")
    app.model.add_user_statement("pattern", "Ajuda com as finanças.")
    app.model.upsert_node(
        "goal", "Private Pilates appointment.", session_id="past", never_initiate=True
    )
    app.model.add_boundary("never_initiate", "private")
    note = prompt(app, question, app.store.create_session())
    assert "Pilates practice. - Relieves tension. -> A slower pace." in note
    assert "estudios" not in note
    assert "finanças" not in note
    assert "appointment" not in note


@pytest.mark.parametrize(
    ("language", "closed", "reopened"),
    [
        ("en", "That recital already happened.", "My recital is back on."),
        ("pt", "O recital já aconteceu.", "O recital foi remarcado."),
        ("es", "Cancelé el recital.", "El recital se reprogramó."),
    ],
)
def test_dated_plan_correction_survives_reopen_without_mutating_the_plan(
    app: ContextAssembler,
    language: str,
    closed: str,
    reopened: str,
) -> None:
    past = app.store.create_session()
    plan = "Attend the recital tomorrow."
    unrelated = "Go to the dentist tomorrow."
    claim = app.model.add_user_statement("goal", plan)
    assert claim is not None
    app.model.add_user_statement("goal", unrelated)
    app.store.end_session(past, "The recital is tomorrow. A recital photo album.")
    current = app.store.create_session()
    before = prompt(app, "Tell me about my recital.", current)
    assert plan in before
    assert "recital is tomorrow" in before
    app.store.add_turn(current, "user", "voice", language, closed)
    app.store.add_turn(current, "assistant", "voice", language, reopened)
    for sid in (current, app.store.create_session()):
        reloaded = ContextAssembler(app.model, app.store, embedder=CrowdedEmbedder())
        note = prompt(reloaded, "Tell me about my recital.", sid)
        assert plan not in note
        assert "recital is tomorrow" not in note
        assert "photo album" in note
        assert unrelated in note
        assert closed not in note.split(RECENT_MARKER)[0]
        assert plan not in prompt(reloaded, "Hello", sid)
    stored = app.model.get_node(claim)
    assert stored is not None
    assert stored["statement"] == plan
    app.store.add_turn(current, "user", "text", language, reopened)
    assert plan in prompt(app, "Tell me about my recital.", current)


@pytest.mark.parametrize(
    "message",
    [
        'She said "My recital already happened."',
        "My sister's recital already happened.",
        "If my recital already happened, what should I do?",
        "It already happened.",
        "I cancelled the dentist.",
        "Did the recital already happen?",
    ],
)
def test_unlinked_updates_do_not_invalidate_a_dated_plan(
    app: ContextAssembler, message: str
) -> None:
    sid = app.store.create_session()
    plan = "Attend the recital tomorrow."
    app.model.add_user_statement("goal", plan)
    app.store.add_turn(sid, "user", "text", "en", message)
    assert plan in prompt(app, "Tell me about my recital.", sid)


def test_newer_owner_confirmation_wins_over_a_past_cancellation(
    app: ContextAssembler,
) -> None:
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "text", "en", "I cancelled my recital.")
    plan = "Attend the recital tomorrow."
    app.model.add_user_statement("goal", plan)
    assert plan in prompt(app, "Tell me about my recital.", sid)


@pytest.mark.parametrize(
    ("indirect", "direct"),
    [
        (
            "Please translate: do you remember my ceramics photos?",
            "Do you remember my ceramics photos?",
        ),
        (
            "Could you translate this: do you remember my ceramics class?",
            "Do you remember my ceramics class?",
        ),
        (
            "My sister asked, what do you remember about ceramics?",
            "What do you remember about ceramics?",
        ),
        (
            "'What do you remember about ceramics?'",
            "What do you remember about ceramics?",
        ),
        (
            "Luna, traduz para espanhol: o que você lembra de cerâmica?",
            "O que você lembra de cerâmica?",
        ),
        (
            "Minha irmã perguntou se você lembra de cerâmica.",
            "Você lembra de cerâmica?",
        ),
        (
            "¿Podrías traducir esto: qué recuerdas de cerámica?",
            "¿Qué recuerdas de cerámica?",
        ),
        ("Mi hermana preguntó si recuerdas la cerámica.", "¿Recuerdas la cerámica?"),
    ],
)
def test_indirect_request_cannot_raise_a_protected_topic(
    app: ContextAssembler,
    indirect: str,
    direct: str,
) -> None:
    subject = "ceramics" if "ceramics" in direct else "cerâmica"
    app.model.add_user_statement(
        "goal", f"{subject} portrait of Viola.", never_initiate=True
    )
    app.model.add_boundary("never_initiate", subject)
    app.store.end_session(app.store.create_session(), f"Private {subject} kiln.")
    sid = app.store.create_session()
    direct_note = prompt(app, direct, sid)
    assert "Viola" in direct_note
    assert "kiln" in direct_note
    note = prompt(app, indirect, sid)
    assert "Viola" not in note
    assert "kiln" not in note


@pytest.mark.parametrize(
    "update",
    [
        "I already cancelled my recital.",
        "The recital was cancelled yesterday.",
        "The recital already happened. It was great.",
        "Eu já cancelei o recital ontem.",
        "El recital se canceló ayer.",
    ],
)
def test_cancellation_keeps_its_subject_despite_timing_words(
    app: ContextAssembler,
    update: str,
) -> None:
    app.model.add_user_statement("goal", "Attend the recital tomorrow.")
    sid = app.store.create_session()
    app.store.add_turn(sid, "user", "voice", "en", update)
    assert "recital tomorrow" not in prompt(app, "Hello", app.store.create_session())


@pytest.mark.parametrize(
    ("positive", "update", "reversal", "subject"),
    [
        (
            "I like painting.",
            "I used to like painting, but not anymore.",
            "I like painting again.",
            "painting",
        ),
        (
            "Gosto de pintar.",
            "Antes eu gostava de pintar, mas não mais.",
            "Voltei a gostar de pintar.",
            "pintar",
        ),
        (
            "Me gusta el ajedrez.",
            "Antes me gustaba el ajedrez pero ya no.",
            "Me vuelve a gustar el ajedrez.",
            "ajedrez",
        ),
        (
            "I like painting.",
            "I don't like painting anymore.",
            "I like painting again.",
            "painting",
        ),
        (
            "I enjoy painting.",
            "I no longer enjoy painting.",
            "I enjoy painting again.",
            "painting",
        ),
        (
            "Gosto de pintar.",
            "Não gosto mais de pintar.",
            "Voltei a gostar de pintar.",
            "pintar",
        ),
        (
            "Me gusta el ajedrez.",
            "Antes me gustaba el ajedrez, pero ya no.",
            "Me vuelve a gustar el ajedrez.",
            "ajedrez",
        ),
    ],
)
def test_explicit_preference_change_filters_matching_positive_claim_not_the_topic(
    app: ContextAssembler,
    positive: str,
    update: str,
    reversal: str,
    subject: str,
) -> None:
    app.model.add_user_statement("preference", positive)
    app.model.add_user_statement("preference", "I enjoy gardening.")
    old = app.store.create_session()
    app.store.end_session(old, f"{positive} A book about {subject}.")
    sid = app.store.create_session()
    assert positive in prompt(app, subject, sid)
    app.store.add_turn(sid, "user", "voice", "en", update)
    current = app.store.create_session()
    note = prompt(app, subject, current)
    assert positive not in note
    assert "I enjoy gardening." in note
    assert "A book" in note
    assert positive not in prompt(app, "Hello", current)
    app.store.add_turn(current, "user", "text", "en", reversal)
    assert positive in prompt(app, subject, current)


@pytest.mark.parametrize("question", [
    "Tô testando a voooz e o sistema de memória. Aliás, o que você lembraaa dos nossos últimos dois papos?",
    "O que você lembra das nossas duas últimas conversas?",
    "Você lembra dos últimos 2 papos?",
    "What do you remember about our last two chats?",
    "What did we discuss in the previous 2 sessions?",
    "¿Qué recuerdas de nuestras dos últimas conversaciones?",
    "¿Qué hablamos en las últimas dos charlas?",
])
def test_spoken_recall_anchors_both_prior_chats_before_topic_matching(
    app: ContextAssembler, question: str,
) -> None:
    app.store.end_session(app.store.create_session(), "Testando o sistema de memória.")
    app.store.end_session(app.store.create_session(), "Ceramics class.")
    app.store.end_session(app.store.create_session(), "Clock restoration.")
    sid = app.store.create_session()
    app.store.end_session(app.store.create_session(), "A later recital.")
    note = prompt(app, question, sid)
    assert "Clock restoration." in note
    assert "Ceramics class." in note
    assert "memória" not in note
    assert "recital" not in note
    assert "two preceding conversations" in note
    assert note.index("Clock restoration.") < note.index("Ceramics class.")


@pytest.mark.parametrize("latest", [None, "Private studio."])
def test_missing_recent_summary_does_not_shift_the_two_chat_window(
    app: ContextAssembler, latest: str | None,
) -> None:
    app.model.add_boundary("never_initiate", "private studio")
    app.store.end_session(app.store.create_session(), "Older recital.")
    app.store.end_session(app.store.create_session(), "Ceramics class.")
    app.store.end_session(app.store.create_session(), latest)
    sid = app.store.create_session()
    question = "Testando. Aliás, o que você lembraaa dos nossos últimos dois papos?"
    note = prompt(app, question, sid)
    assert "Ceramics class." in note
    assert "second most recent" in note
    assert "Older recital." not in note
    assert "Private studio." not in note
    app.store.add_turn(sid, "user", "voice", "pt", question)
    app.store.add_turn(sid, "assistant", "voice", "pt", "Ceramics class.")
    more = prompt(app, "E o que mais?", sid)
    assert "two preceding conversations" in more
    assert "Older recital." not in more
    assert "Private studio." not in more


def test_scoped_recall_keeps_the_requested_topic_and_respects_indirect_speech(app: ContextAssembler) -> None:
    app.store.end_session(app.store.create_session(), "Older ceramics discussion.")
    app.store.end_session(app.store.create_session(), "A recital.")
    app.store.end_session(app.store.create_session(), "Ceramics class. A bike ride.")
    sid = app.store.create_session()
    note = prompt(app, "What did we discuss about ceramics in our last two chats?", sid)
    assert "Ceramics class." in note
    assert "Older ceramics" not in note
    assert "bike ride" not in note
    assert "recital" not in note
    for indirect in (
        "Translate: what do you remember from our last two chats?",
        "Ele perguntou: o que você lembra dos nossos dois últimos papos?",
        "Não responda. Aliás, o que você lembra das últimas duas conversas?",
        "Can you access our last two conversations?",
    ):
        assert "two preceding conversations" not in prompt(app, indirect, sid)


def test_two_chat_scope_ignores_an_empty_connection_and_keeps_both_topic_matches(app: ContextAssembler) -> None:
    app.store.end_session(app.store.create_session(), "Ceramics at the old studio.")
    for text in ["Ceramics glaze. A fishing trip.", "Ceramics exhibition. A concert."]:
        sid = app.store.create_session()
        app.store.add_turn(sid, "user", "text", "en", text)
        app.store.end_session(sid, text)
    app.store.create_session()
    note = prompt(app, "What did we discuss about ceramics in our last two chats?", app.store.create_session())
    note = note.split(RECENT_MARKER)[0]
    assert "glaze" in note
    assert "exhibition" in note
    assert "old studio" not in note
    assert "fishing" not in note
    assert "concert" not in note


def test_first_spoken_recall_can_precede_storage_but_not_follow_deletion(app: ContextAssembler) -> None:
    app.store.end_session(app.store.create_session(), "Previous recital.")
    question = "What do you remember from our last two chats?"
    assert "Previous recital." in prompt(app, question, "first-spoken-turn")
    result = app.assemble(question, "missing", require_stored_session=True)
    assert "Previous recital." not in str(result["note"])
    deleted = app.store.create_session()
    app.store.delete_session(deleted)
    assert "Previous recital." not in prompt(app, question, deleted)
