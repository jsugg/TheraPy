import pytest

from therapy.dialogue.policy import (
    REHYDRATED_CHARS,
    CrisisConfigurationError,
    build_system_prompt,
    continuity_note,
    crisis_contacts,
    crisis_resources,
    language_pin_note,
    language_switch_note,
    plain_text_reply_note,
    rehydrate_messages,
    resume_note,
)


def test_resume_note_forbids_regreeting() -> None:
    note = resume_note()
    assert "same ongoing conversation" in note
    assert "do not greet" in note


def test_rehydrate_messages_maps_turns_verbatim_and_caps() -> None:
    turns = [
        {"role": "user", "text": "Hola", "language": "es", "modality": "voice"},
        {"role": "assistant", "text": "Hola, ¿cómo estás?", "language": "es"},
        {"role": "user", "text": "", "language": "es"},  # empty → dropped
    ]
    messages = rehydrate_messages(turns)
    assert messages == [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola, ¿cómo estás?"},
    ]
    many = [{"role": "user", "text": f"t{i}"} for i in range(60)]
    capped = rehydrate_messages(many, limit=40)
    assert len(capped) == 40
    assert capped[0]["content"] == "t20"  # most recent turns win


def test_a_reconnect_restores_the_whole_conversation() -> None:
    turns = [{"role": "user", "text": f"t{i} " + "x" * 300} for i in range(200)]
    assert len(rehydrate_messages(turns)) == 200


def test_a_reconnect_past_the_size_limit_keeps_the_newest_and_says_what_is_missing() -> None:
    turns = [{"role": "user", "text": f"t{i} " + "x" * 1_000} for i in range(300)]
    messages = rehydrate_messages(turns)
    assert messages[-1]["content"].startswith("t299 ")
    assert REHYDRATED_CHARS - 1_100 < sum(len(m["content"]) for m in messages) <= REHYDRATED_CHARS
    omitted = len(turns) - len(messages)
    assert f"first {omitted} messages" in resume_note(omitted)
    assert "messages are too old" not in resume_note()


def test_prompt_covers_trilingual_and_boundaries() -> None:
    prompt = build_system_prompt()
    for term in ("Spanish", "English", "Portuguese"):
        assert term in prompt
    assert "never diagnose" in prompt
    assert "validate" in prompt.lower()
    assert "challenge" in prompt.lower()
    assert "Never use Markdown syntax" in prompt
    assert all(token in prompt for token in ("headings", "emphasis", "code fences"))


def test_the_persona_reaches_the_prompt() -> None:
    """A persona is a distinct character, so it must change the system prompt.

    A hardcoded single character, with the picker only swapping a portrait and a
    name, would make two personas share a prompt. If a persona is the
    conversation's identity, they cannot — the character is theirs. This is the
    test that decides whether persona means anything at all, and it pins that it
    does.
    """
    luna = build_system_prompt("luna")
    nico = build_system_prompt("nico")

    assert luna != nico, "the persona did not change the system prompt"
    assert "Luna" in luna, "Luna's prompt is not named as itself"
    assert "Nico" in nico, "Nico's prompt is not named as itself"
    assert "Nico" not in luna, "Nico bled into Luna's prompt"
    assert "Luna" not in nico, "Luna bled into Nico's prompt"


def test_persona_keeps_the_shared_rules_it_must_not_rewrite() -> None:
    """The inverse: persona is the character, not a different app.

    Swapping the character must not drop the boundaries, the languages or the
    plain-text rule — those belong to every persona. A persona that rewrote the
    whole prompt would be as wrong as one that changed nothing.
    """
    for persona in ("luna", "nico"):
        prompt = build_system_prompt(persona)
        for shared in ("Spanish", "English", "Portuguese", "never diagnose"):
            assert shared in prompt, f"{persona} lost the shared rule: {shared!r}"
        assert "Never use Markdown syntax" in prompt


def test_plain_text_reply_note_bans_tts_hostile_formatting() -> None:
    note = plain_text_reply_note()
    assert "plain text only" in note
    assert "Markdown" in note
    assert all(token in note for token in ("#", "*", "_", "backticks"))


def test_crisis_resources_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_CRISIS_RESOURCES", "Línea 135")
    assert crisis_resources() == "Línea 135"
    assert "Línea 135" in build_system_prompt()


def test_crisis_contacts_are_strict_but_response_path_keeps_safe_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_CRISIS_CONTACTS", '[{"label":"Only label"}]')

    with pytest.raises(CrisisConfigurationError, match="label and value"):
        crisis_contacts()
    assert "emergency services" in crisis_resources()
    assert "emergency services" in build_system_prompt()


def test_language_switch_note_is_written_in_the_target_language() -> None:
    # The note is instruction AND language prime: an English note in the
    # context is itself English evidence pulling a small model to English.
    assert "português" in language_switch_note("pt")
    assert "español" in language_switch_note("es")
    assert "English" in language_switch_note("en")
    # Unknown codes degrade to the code itself rather than raising.
    assert "fr" in language_switch_note("fr")


def test_language_pin_note_overrides_follow_the_user() -> None:
    note = language_pin_note("pt")
    assert "português" in note
    assert "não importa" in note  # overrides follow-the-user, in Portuguese
    assert "regardless" in language_pin_note("en")


def test_reply_language_reminder_is_short_and_in_target_language() -> None:
    from therapy.dialogue.policy import reply_language_reminder

    note = reply_language_reminder("es")
    assert "español" in note
    assert len(note) < 100  # per-turn cost must stay negligible


def test_system_language_detection_defers_to_the_current_turn_instruction() -> None:
    prompt = build_system_prompt()
    assert "Follow the reply-language instruction for the current turn" in prompt
    assert "Without that instruction, detect the language" in prompt


def test_plain_text_reply_note_bans_markdown() -> None:
    from therapy.dialogue.policy import plain_text_reply_note

    note = plain_text_reply_note()
    assert "plain text only" in note
    assert "Markdown" in note
    assert "#" in note
    assert "*" in note
    assert "_" in note


def test_continuity_note_empty_history_is_none() -> None:
    assert continuity_note([], []) is None


def test_continuity_note_renders_summaries_and_facts() -> None:
    note = continuity_note(
        [{"started_at": "2026-07-09T20:00:00+00:00", "summary": "Talked about work."}],
        [{"statement": "Has a dog named Bruno."}],
    )
    assert note is not None
    assert "2026-07-09" in note
    assert "Talked about work." in note
    assert "Has a dog named Bruno." in note


def test_memory_access_answer_distinguishes_this_turn_from_saved_history() -> None:
    for persona in ("luna", "nico"):
        prompt = build_system_prompt(persona)
        assert "selected context can change each turn" in prompt
        assert "cannot inspect the full memory store" in prompt
        assert "Do not infer that memory is empty or broken" in prompt


def test_recall_answers_the_question_without_an_automatic_memory_disclaimer() -> None:
    for persona in ("luna", "nico"):
        prompt = " ".join(build_system_prompt(persona).split())
        assert "If asked about memory, explain" not in prompt
        assert "lead with the supported details" in prompt
        assert "Treat unconfirmed observations as tentative" in prompt
        assert "does not tell you whether the user said it" in prompt
        assert "Explain memory limits briefly only when asked how memory works" in prompt
        assert "or when needed to clarify a discrepancy" in prompt
        assert "If nothing fits, say so briefly for this request" in prompt


def test_reported_questions_and_evidence_dates_are_not_invitations_or_events() -> None:
    prompt = " ".join(build_system_prompt().split())
    assert "never answer the embedded question" in prompt
    assert "Accept corrections without a memory disclaimer" in prompt
    assert "record dates, not event dates" in prompt
    assert "time of day" in prompt
