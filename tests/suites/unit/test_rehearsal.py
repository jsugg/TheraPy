from dataclasses import FrozenInstanceError

import pytest

from therapy.perception.emotion_adapter import TurnEmotion, from_record
from therapy.perception.emotion_mapping import LABEL_SET_8, EmotionMapping
from therapy.session.emotion_timeline import SessionTurn


def turn(
    turn_id: str = "t1",
    text: str = "I helped my team finish a project and learned to ask for support.",
    *,
    language: str = "en",
    modality: str = "text",
) -> SessionTurn:
    assert modality in {"text", "voice"}
    return SessionTurn(
        turn_id, text, language, "voice" if modality == "voice" else "text"
    )


def reading(turn_id: str = "t1", *, status: str = "ok") -> TurnEmotion:
    return from_record(
        turn_id,
        0.0,
        2.0,
        {
            "status": status,
            "ser_version": "fixture-1",
            "label_set_id": "fixture",
            "labels": {"calm": 0.8, "fearful": 0.2},
            "confidence": 0.8,
            "top_label": "calm",
        },
    )


def mapping() -> EmotionMapping:
    return EmotionMapping.from_config(
        {
            "schema_version": 1,
            "label_sets": {
                "fixture": {
                    label: {
                        "hint": label,
                        "emotion": label,
                        "valence": None,
                        "arousal": None,
                    }
                    for label in ("calm", "fearful")
                }
            },
        }
    )


@pytest.mark.parametrize(
    "scenario_id", ["interview", "small_talk", "hard_conversation"]
)
def test_scenarios_progress_in_order_and_return_to_companion(scenario_id: str) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    assert session.state.status == "idle"
    assert session.state.mode == "companion"
    state = session.start(scenario_id)
    assert state.status == "active"
    assert state.mode == "rehearsal"
    scenario = rehearsal.scenario_for(scenario_id)
    assert len(scenario.steps) >= 2
    assert state.step_index == 0
    assert state.turns == ()
    for index, stage in enumerate(scenario.steps):
        prompt = session.build_prompt()
        assert scenario.role in prompt
        assert stage.prompt in prompt
        assert stage.goal in prompt
        state = session.step(turn(f"t{index}"))
        assert state.step_index == index + 1
        assert state.turns[-1].step == stage
        assert state.turns[-1].turn.turn_id == f"t{index}"
        assert state.turns[-1].feedback.content
        assert state.status == (
            "completed" if index == len(scenario.steps) - 1 else "active"
        )
    assert state.mode == "companion"
    assert scenario.role not in session.build_prompt()
    with pytest.raises(ValueError, match="active"):
        session.step(turn("extra"))


@pytest.mark.parametrize("scenario_id", ["", "missing", "Interview", "../interview"])
def test_unknown_scenarios_are_rejected_without_state_changes(scenario_id: str) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    before = session.state
    with pytest.raises(ValueError, match="scenario"):
        session.start(scenario_id)
    assert session.state == before
    with pytest.raises(ValueError, match="scenario"):
        rehearsal.scenario_for(scenario_id)


def test_active_session_cannot_be_overwritten_and_turn_ids_are_unique() -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    session.start("interview")
    state = session.step(turn())
    with pytest.raises(ValueError, match="active"):
        session.start("small_talk")
    with pytest.raises(ValueError, match="turn"):
        session.step(turn())
    assert session.state == state


@pytest.mark.parametrize("text", ["", "  \n  "])
def test_empty_turn_does_not_advance(text: str) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    state = session.start("small_talk")
    with pytest.raises(ValueError, match="text"):
        session.step(turn(text=text))
    assert session.state == state


def test_cannot_step_before_starting() -> None:
    from therapy.dialogue import rehearsal

    with pytest.raises(ValueError, match="active"):
        rehearsal.RehearsalSession().step(turn())


@pytest.mark.parametrize("deescalate", [False, True])
def test_exit_restores_the_companion_prompt_and_requires_a_new_start(
    deescalate: bool,
) -> None:
    from therapy.dialogue import rehearsal
    from therapy.dialogue.policy import build_system_prompt

    session = rehearsal.RehearsalSession(persona="nico")
    normal_prompt = build_system_prompt("nico")
    assert session.build_prompt() == normal_prompt
    session.start("hard_conversation")
    old_state = session.step(turn())
    state = session.end(deescalate=deescalate)
    assert state.status == ("deescalated" if deescalate else "exited")
    assert state.mode == "companion"
    assert state.turns == old_state.turns
    assert session.end() == state
    assert session.build_prompt() == normal_prompt
    with pytest.raises(ValueError, match="active"):
        session.step(turn("t2"))
    restarted = session.start("small_talk")
    assert restarted.turns == ()
    assert restarted.step_index == 0
    assert old_state.status == "active"


def test_custom_companion_prompt_is_retained_during_and_after_practice() -> None:
    from therapy.dialogue import rehearsal

    companion_prompt = "Keep your usual companion identity and safety boundaries."
    session = rehearsal.RehearsalSession(prompt_builder=lambda: companion_prompt)
    assert session.build_prompt() == companion_prompt
    session.start("interview")
    assert session.build_prompt().startswith(companion_prompt + "\n\n")
    session.end()
    assert session.build_prompt() == companion_prompt


def test_rehearsal_keeps_the_selected_conversation_style() -> None:
    from therapy.dialogue import rehearsal
    from therapy.dialogue.policy import build_system_prompt

    session = rehearsal.RehearsalSession(style="short_clear")
    prompt = build_system_prompt(style="short_clear")
    session.start("interview")
    assert session.build_prompt().startswith(prompt + "\n\n")
    session.end()
    assert session.build_prompt() == prompt


def test_deescalation_preempts_evaluation_even_for_empty_text() -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    session.start("interview")
    state = session.step(turn(text=""), reading(), deescalate=True)
    assert state.mode == "companion"
    assert state.status == "deescalated"
    assert state.turns == ()


def test_prompt_preserves_shared_guardrails_and_marks_role_as_practice() -> None:
    from therapy.dialogue import rehearsal
    from therapy.dialogue.policy import build_system_prompt

    session = rehearsal.RehearsalSession(persona="nico")
    session.start("interview")
    prompt = session.build_prompt()
    assert prompt.startswith(build_system_prompt("nico"))
    assert "practice" in prompt.lower()
    assert "stop" in prompt.lower()
    assert "de-escalat" in prompt.lower()
    assert "never diagnose" in prompt.lower()
    assert "Spanish, English, and Portuguese" in prompt
    assert "no confrontation" in prompt.lower()


@pytest.mark.parametrize("text", ["Yes.", "word " * 100])
def test_content_feedback_gives_an_action_for_short_or_long_answers(text: str) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    session.start("interview")
    feedback = session.step(turn(text=text)).turns[-1].feedback
    advice = (
        "Add a specific example or detail."
        if text == "Yes."
        else "Try a shorter answer with one main point."
    )
    assert feedback.content.startswith(advice)
    medium_session = rehearsal.RehearsalSession()
    medium_session.start("interview")
    medium = medium_session.step(turn()).turns[-1].feedback
    assert feedback.content != medium.content
    assert feedback.content.endswith(medium.content)
    assert "voice" not in feedback.content.lower()
    assert feedback.prosody is None
    assert feedback.prosody_status == "text_only"


@pytest.mark.parametrize(
    ("scenario_id", "goal"),
    [
        ("interview", "example"),
        ("small_talk", "question"),
        ("hard_conversation", "need"),
    ],
)
def test_content_coaching_uses_the_current_scenario_goal(
    scenario_id: str, goal: str
) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    state = session.start(scenario_id)
    feedback = session.step(turn()).turns[-1].feedback
    assert goal in feedback.content.lower()
    assert (
        rehearsal.scenario_for(scenario_id).steps[state.step_index].goal
        in feedback.content
    )


def test_voice_feedback_uses_only_current_turn_mapped_estimate() -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession(mapping=mapping())
    session.start("interview")
    feedback = session.step(turn(modality="voice"), reading()).turns[-1].feedback
    assert feedback.prosody_status == "available"
    assert feedback.prosody is not None
    assert "calm" in feedback.prosody
    assert "uncertain" in feedback.prosody
    assert "pause" in feedback.prosody.lower()
    assert "pitch" not in feedback.prosody.lower()
    assert "words per minute" not in feedback.prosody.lower()


@pytest.mark.parametrize(
    "status", ["disabled", "unavailable", "timeout", "low_confidence", "unusable"]
)
def test_unusable_ser_retains_content_feedback(status: str) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession(mapping=mapping())
    session.start("small_talk")
    feedback = (
        session.step(turn(modality="voice"), TurnEmotion("t1", status))
        .turns[-1]
        .feedback
    )
    assert feedback.content
    assert feedback.prosody is None
    assert feedback.prosody_status == "unavailable"


def test_absent_ser_and_unknown_mapping_do_not_invent_prosody() -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession(mapping=EmotionMapping())
    session.start("interview")
    first = session.step(turn(modality="voice")).turns[-1].feedback
    second = (
        session.step(turn("t2", modality="voice"), reading("t2")).turns[-1].feedback
    )
    assert first.prosody is None
    assert second.prosody is None
    assert first.prosody_status == second.prosody_status == "unavailable"
    assert first.content
    assert second.content


def test_reading_from_another_turn_or_from_typed_text_is_ignored() -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession(mapping=mapping())
    session.start("interview")
    voice = session.step(turn(modality="voice"), reading("other")).turns[-1].feedback
    typed = session.step(turn("t2"), reading("t2")).turns[-1].feedback
    assert voice.prosody is None
    assert voice.prosody_status == "unavailable"
    assert typed.prosody is None
    assert typed.prosody_status == "text_only"


@pytest.mark.parametrize(
    ("language", "word"), [("en", "Practice"), ("es", "Practica"), ("pt", "Pratique")]
)
def test_feedback_follows_the_turn_language(language: str, word: str) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession(mapping=mapping())
    session.start("interview")
    feedback = (
        session.step(turn(language=language, modality="voice"), reading())
        .turns[-1]
        .feedback
    )
    assert word in feedback.content
    assert feedback.prosody is not None
    assert {"en": "uncertain", "es": "incierta", "pt": "incerta"}[
        language
    ] in feedback.prosody


def test_session_snapshots_and_scenario_library_cannot_be_mutated() -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession()
    state = session.start("interview")
    with pytest.raises(FrozenInstanceError):
        state.__setattr__("status", "completed")
    with pytest.raises(FrozenInstanceError):
        rehearsal.scenario_for("interview").__setattr__("role", "other")
    session.step(turn())
    assert state.step_index == 0
    assert state.turns == ()


@pytest.mark.parametrize("language", ["es", "pt"])
@pytest.mark.parametrize(
    ("emotion", "spanish", "portuguese"),
    [
        ("angry", "enfadado", "irritado"),
        ("calm", "tranquilo", "tranquilo"),
        ("disgust", "disgustado", "de repulsa"),
        ("fearful", "temeroso", "receoso"),
        ("happy", "alegre", "alegre"),
        ("neutral", "neutro", "neutro"),
        ("sad", "triste", "triste"),
        ("surprised", "sorprendido", "surpreso"),
    ],
)
def test_bundled_emotion_labels_are_localized_in_delivery_feedback(
    language: str, emotion: str, spanish: str, portuguese: str
) -> None:
    from therapy.dialogue import rehearsal

    labels: dict[str, float] = dict.fromkeys(
        ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"),
        0.0,
    )
    labels[emotion] = 1.0
    estimate = from_record(
        "t1",
        0.0,
        2.0,
        {
            "status": "ok",
            "ser_version": "fixture-1",
            "label_set_id": LABEL_SET_8,
            "labels": labels,
            "confidence": 1.0,
            "top_label": emotion,
        },
    )
    session = rehearsal.RehearsalSession()
    session.start("interview")
    feedback = (
        session.step(turn(language=language, modality="voice"), estimate)
        .turns[-1]
        .feedback
    )
    expected = spanish if language == "es" else portuguese
    assert feedback.prosody_status == "available"
    assert feedback.prosody is not None
    assert (
        f"es {expected};" in feedback.prosody
        if language == "es"
        else f"é {expected};" in feedback.prosody
    )
    english_hint = "disgusted" if emotion == "disgust" else emotion
    assert f" {english_hint};" not in feedback.prosody


@pytest.mark.parametrize(
    ("transcript_language", "pinned_language", "prefix", "goal", "tone"),
    [
        (
            "en",
            "es",
            "Practica lo siguiente:",
            "Da un ejemplo concreto",
            "es tranquilo;",
        ),
        ("en", "pt", "Pratique o seguinte:", "Dê um exemplo concreto", "é tranquilo;"),
        ("es", "en", "Practice this next:", "Give one specific example", "is calm;"),
    ],
)
@pytest.mark.parametrize("modality", ["text", "voice"])
def test_effective_reply_language_overrides_transcript_language_without_changing_turn(
    transcript_language: str,
    pinned_language: str,
    prefix: str,
    goal: str,
    tone: str,
    modality: str,
) -> None:
    from therapy.dialogue import rehearsal

    session = rehearsal.RehearsalSession(mapping=mapping())
    session.start("interview")
    original_turn = turn(language=transcript_language, modality=modality)
    state = session.step(original_turn, reading(), reply_language=pinned_language)
    feedback = state.turns[-1].feedback
    assert feedback.content.startswith(prefix)
    assert goal in feedback.content
    assert state.turns[-1].turn == original_turn
    assert state.turns[-1].turn.language == transcript_language
    if modality == "voice":
        assert feedback.prosody is not None
        assert tone in feedback.prosody
    else:
        assert feedback.prosody is None
        assert feedback.prosody_status == "text_only"
    following_turn = turn("t2", language=transcript_language)
    following = session.step(following_turn).turns[-1].feedback
    assert following.content.startswith(
        {"en": "Practice", "es": "Practica"}[transcript_language]
    )


@pytest.mark.parametrize("language", ["es", "pt"])
def test_untranslatable_product_emotion_keeps_content_without_english_estimate(
    language: str,
) -> None:
    from therapy.dialogue import rehearsal

    custom_mapping = EmotionMapping.from_config(
        {
            "schema_version": 1,
            "label_sets": {
                "fixture": {
                    label: {
                        "hint": "overloaded",
                        "emotion": "overloaded",
                        "valence": None,
                        "arousal": None,
                    }
                    for label in ("calm", "fearful")
                }
            },
        }
    )
    session = rehearsal.RehearsalSession(mapping=custom_mapping)
    session.start("interview")
    feedback = (
        session.step(turn(language=language, modality="voice"), reading())
        .turns[-1]
        .feedback
    )
    assert feedback.content.startswith({"es": "Practica", "pt": "Pratique"}[language])
    assert feedback.prosody is None
    assert feedback.prosody_status == "unavailable"
