"""Reply-language choice (SPEC §7) — including the two normative examples."""

import pytest

from therapy.dialogue.language_choice import (
    ReplyLanguage,
    dominant_language,
    label_language,
    reply_language_override_effect,
)

# --- dominant_language: word-level majority ---------------------------------


def test_spec_example_minority_words_do_not_flip() -> None:
    # SPEC §7 normative: the lone "ok" must not flip a Spanish phrase.
    assert dominant_language("Todo bien, me estoy sintiendo ok", current="es") == "es"


def test_spec_example_mid_phrase_dominance_flip() -> None:
    # SPEC §7 normative: English majority after a Spanish opening → English.
    phrase = "Sí, todo bien… though… no… actually things have been hard lately"
    assert dominant_language(phrase, current="es") == "en"


def test_monolingual_phrases() -> None:
    assert dominant_language("I finally finished the project today", "es") == "en"
    assert dominant_language("Hoy fue un día muy largo en el trabajo", "en") == "es"
    assert dominant_language("Hoje foi um dia bem longo no trabalho", "en") == "pt"


def test_empty_or_undetectable_keeps_current() -> None:
    assert dominant_language("", "pt") == "pt"
    assert dominant_language("…", "pt") == "pt"
    assert dominant_language("42", "es") == "es"


@pytest.mark.parametrize("text", ["no", "me", "a", "ok", "Okay!", "¡OK!"])
@pytest.mark.parametrize("current", ["es", "en", "pt"])
def test_ambiguous_shared_words_keep_current(text: str, current: str) -> None:
    assert dominant_language(text, current) == current


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hoy estoy con mucho stress", "es"),
        ("Hoje estou com muito stress", "pt"),
        ("Estoy bien, todo ok", "es"),
        ("Estou bem, tudo ok", "pt"),
    ],
)
def test_loanwords_do_not_override_the_phrase_language(
    text: str, expected: str
) -> None:
    assert dominant_language(text, "en") == expected


@pytest.mark.parametrize("text", ["no", "me", "a", "ok"])
def test_ambiguous_opening_does_not_establish_the_default_language(text: str) -> None:
    choice = ReplyLanguage(initial="en")
    assert choice.note_phrase(text) == "en"
    assert choice.note_phrase("¡Hola! ¿Cómo estás?") == "es"


@pytest.mark.parametrize(
    ("text", "expected", "established"),
    [
        ("Eu nao consigo dormir", "pt", True),
        ("Me gusta ir al parque", "es", True),
        ("Hola como estas", "es", False),
    ],
)
def test_clear_unaccented_phrases_can_switch_language(
    text: str,
    expected: str,
    established: bool,
) -> None:
    assert (
        ReplyLanguage(initial="en", established=established).note_phrase(text)
        == expected
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [("I am feeling en crisis", "en"), ("estoy mas tranquilo", "es")],
)
@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_single_segment_uses_the_confidence_of_the_language_it_returns(
    text: str,
    expected: str,
    current: str,
) -> None:
    assert dominant_language(text, current) == expected


@pytest.mark.parametrize("text", ["ok 👍", "“ok”", "OK:", "\t✨Okay! 👍\n"])
@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_decorated_acknowledgements_do_not_establish_language(
    text: str,
    current: str,
) -> None:
    choice = ReplyLanguage(initial=current)
    assert dominant_language(text, current) == current
    assert choice.note_phrase(text) == current
    assert choice.note_phrase("¡Hola! ¿Cómo estás?") == "es"


@pytest.mark.parametrize("text", ["hospital", "normal", "animal"])
@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_shared_single_word_cognates_remain_uncertain(text: str, current: str) -> None:
    assert dominant_language(text, current) == current


def test_acknowledgement_in_a_multiword_phrase_still_detects_the_phrase() -> None:
    assert dominant_language("Okay, preciso de ajuda para dormir", "en") == "pt"


# --- ReplyLanguage: auto tracking + pin -------------------------------------


def test_auto_follows_dominant_language() -> None:
    choice = ReplyLanguage(initial="en")
    assert choice.note_phrase("Hoy fue un día muy largo en el trabajo") == "es"
    assert choice.note_phrase("Todo bien, me estoy sintiendo ok") == "es"
    assert choice.note_phrase("Actually, let me switch to English now") == "en"


def test_pin_constrains_replies_regardless_of_input() -> None:
    choice = ReplyLanguage(initial="en")
    assert choice.set_pin("pt") == "pt"
    # User keeps speaking Spanish; replies stay pinned to Portuguese.
    assert choice.note_phrase("Hoy fue un día muy largo en el trabajo") == "pt"
    assert choice.pinned == "pt"


def test_unpin_restores_auto_from_latest_phrase() -> None:
    choice = ReplyLanguage(initial="en")
    choice.set_pin("pt")
    choice.note_phrase("Hoy fue un día muy largo en el trabajo")  # auto tracks es
    assert choice.set_pin(None) == "es"


def test_pin_rejects_unsupported_codes() -> None:
    choice = ReplyLanguage()
    with pytest.raises(ValueError, match="Unsupported reply language"):
        choice.set_pin("fr")


def test_short_fragments_never_flip_an_established_language() -> None:
    # A quoted foreign phrase or a VAD-clipped shard is not a switch.
    # established=True: mid-conversation state (or a resumed session).
    choice = ReplyLanguage(initial="en", established=True)
    assert choice.note_phrase("muriendo de sueño") == "en"
    assert choice.note_phrase("Te sueño.") == "en"
    # A full sentence still switches.
    assert choice.note_phrase("Mejor sigamos hablando en español ahora.") == "es"


def test_first_phrase_adopts_the_greeting_language() -> None:
    # Cold start: "¡Hola! ¿Cómo estás?" is only three words — the hysteresis
    # must not glue the session to the English default (field test: Spanish
    # greeting answered in English).
    choice = ReplyLanguage(initial="en")
    assert choice.note_phrase("¡Hola! ¿Cómo estás?") == "es"
    # From then on the hysteresis applies as usual.
    assert choice.note_phrase("Te sueño.") == "es"
    assert choice.note_phrase("Actually, let me switch to English now.") == "en"


# --- reply_language_override_effect: connect/change replay ------------------


def test_auto_override_asserts_no_language() -> None:
    # The bug: a fresh connect replays "auto" while the relay language is
    # still unset and auto defaults to English, so the old code injected an
    # English "user is now speaking English" anchor ahead of a Spanish first
    # turn — gemma then answered the greeting in English (field test
    # 2026-07-11). Auto must produce no voice change and no anchor.
    assert reply_language_override_effect(None, "en", None) == (None, None)
    assert reply_language_override_effect(None, "es", "es") == (None, None)


def test_pin_override_switches_voice_and_anchors_when_language_changes() -> None:
    voice, note = reply_language_override_effect("pt", "pt", None)
    assert voice == "pt"
    assert note is not None
    assert "português" in note.lower()


def test_pin_override_anchors_without_revoicing_when_language_matches() -> None:
    # Pinning the language already in use must still assert the pin (so the
    # model holds it if the user switches) but need not re-voice the TTS.
    voice, note = reply_language_override_effect("es", "es", "es")
    assert voice is None
    assert note is not None
    assert "español" in note.lower()


# --- label_language: honest display tag (broader than the reply set) --------


def test_label_language_names_out_of_scope_languages() -> None:
    # German is out of scope for replies but must be tagged honestly (field
    # test 2026-07-11: German shown as de/pt/none inconsistently).
    assert label_language("Ich möchte wissen, was du darüber denkst.", "pt") == "de"
    assert label_language("Sag mir, was du glaubst, was das Leben ist.", "pt") == "de"


def test_label_language_keeps_supported_languages() -> None:
    assert label_language("Hoy fue un día muy largo en el trabajo.", "en") == "es"
    assert label_language("I finally finished the project today.", "es") == "en"
    assert label_language("Hoje foi um dia bem longo no trabalho.", "en") == "pt"


def test_label_language_falls_back_on_empty_or_uncertain() -> None:
    assert label_language("", "pt") == "pt"
    assert label_language("   ", "es") == "es"
    # A bare number carries no language signal — keep the fallback.
    assert label_language("42", "en") == "en"


@pytest.mark.parametrize(
    ("text", "expected"), [("sí", "es"), ("hola", "es"), ("yes", "en")]
)
@pytest.mark.parametrize("initial", ["en", "es"])
def test_short_opening_establishes_reply_language(
    initial: str, text: str, expected: str
) -> None:
    choice = ReplyLanguage(initial=initial)
    assert choice.note_phrase(text) == expected
    assert choice.note_phrase("yes" if expected == "es" else "hola") == expected


def test_cold_start_then_bilingual_switches() -> None:
    choice = ReplyLanguage(initial="en")
    phrases = [
        "sí",
        "necesito ayuda",
        "I need some help today",
        "Hoy sí necesito más ayuda",
    ]
    assert [choice.note_phrase(phrase) for phrase in phrases] == [
        "es",
        "es",
        "en",
        "es",
    ]


def test_mixed_opening_chooses_the_majority_language() -> None:
    assert ReplyLanguage(initial="es").note_phrase("estoy having a bad day") == "en"
