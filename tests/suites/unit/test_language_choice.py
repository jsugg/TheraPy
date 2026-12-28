"""Reply-language choice — including the two normative examples."""

import pytest

from therapy.dialogue.language_choice import (
    ReplyLanguage,
    dominant_language,
    label_language,
    preload_language_models,
    reply_language_override_effect,
)
from therapy.dialogue.policy import follow_words_note

# --- dominant_language: word-level majority ---------------------------------


def test_spec_example_minority_words_do_not_flip() -> None:
    # Normative: the lone "ok" must not flip a Spanish phrase.
    assert dominant_language("Todo bien, me estoy sintiendo ok", current="es") == "es"


def test_spec_example_mid_phrase_dominance_flip() -> None:
    # Normative: English majority after a Spanish opening → English.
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
def test_loanwords_do_not_override_the_phrase_language(text: str, expected: str) -> None:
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
    text: str, expected: str, established: bool,
) -> None:
    assert ReplyLanguage(initial="en", established=established).note_phrase(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("I am feeling en crisis", "en"), ("estoy mas tranquilo", "es")],
)
@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_single_segment_uses_the_confidence_of_the_language_it_returns(
    text: str, expected: str, current: str,
) -> None:
    assert dominant_language(text, current) == expected


@pytest.mark.parametrize("text", ["ok 👍", "“ok”", "OK:", "\t✨Okay! 👍\n"])
@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_decorated_acknowledgements_do_not_establish_language(
    text: str, current: str,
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


def test_recomputing_a_turn_restores_its_cold_baseline_and_keeps_the_pin() -> None:
    choice = ReplyLanguage(initial="en")
    base = choice.baseline
    assert choice.note_phrase("Hoy fue un día muy largo en el trabajo") == "es"
    choice.set_pin("en")
    assert choice.recompute_coalesced_turn(base, "Oi, tudo bem?") == "en"
    assert choice.set_pin(None) == "pt"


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


@pytest.mark.parametrize(("ongoing", "text"), [
    ("es", "Thanks."), ("pt", "Ok, thanks!"), ("pt", "Hey"), ("es", "Good night"), ("es", "Não."),
    ("en", "Obrigado."), ("pt", "Gracias."), ("en", "Gracias."), ("en", "muriendo de sueño"), ("en", "Te sueño."),
])
def test_a_courtesy_or_a_quote_never_flips_an_ongoing_conversation(ongoing: str, text: str) -> None:
    """The recogniser's label, or a typed message's, agrees with the words here, as it does in the app."""
    for heard in ("en", "es", "pt", label_language(text, "") or None):
        choice = ReplyLanguage(initial=ongoing, established=True)
        assert choice.note_phrase(text, heard) == ongoing, heard


def test_first_phrase_adopts_the_greeting_language() -> None:
    # Cold start: "¡Hola! ¿Cómo estás?" is only three words — the hysteresis
    # must not glue the session to the English default (field test: Spanish
    # greeting answered in English).
    choice = ReplyLanguage(initial="en")
    assert choice.note_phrase("¡Hola! ¿Cómo estás?") == "es"
    # From then on the hysteresis applies as usual.
    assert choice.note_phrase("Te sueño.") == "es"
    assert choice.note_phrase("Actually, let me switch to English now.") == "en"


_OPENINGS = {
    "pt": [
        "Oi", "Olá, Luna.", "Oi, Luna. Bom dia!", "E aí, Luna?", "Luna, tudo bem?", "Luna, está aí?", "Preciso falar.",
        "Quero conversar.", "Estou triste.", "Tô mal hoje.", "Luna, quero desabafar.", "Vamos conversar?", "Que dia!",
        "Luna, bora conversar.", "Luna, que saudade!", "Fala, Nico!", "Não dormi nada.", "Está tudo bem.", "Alô, Luna?",
    ],
    "es": [
        "Hola", "Hola, Luna. ¡Buen día!", "Luna, ¿estás ahí?", "Necesito hablar.", "Estoy triste.", "No dormí nada.",
        "Me acabo de despertar.", "Che, Luna.", "Está todo bien.", "¿Hablamos?", "Me peleé con mi mamá.", "¡Qué día!",
    ],
    "en": [
        "Hi Luna", "Hello", "Luna, are you there?", "I'm sad.", "I'm scared.", "Luna, help me.", "Let's talk.",
        "I'm nervous.", "So so.", "Morning, Nico.", "What a day!", "I need to talk.",
    ],
}


@pytest.mark.parametrize(
    ("text", "language"), [(text, language) for language, said in _OPENINGS.items() for text in said]
)
@pytest.mark.parametrize("heard", ["en", "es", "pt", "it", None])
@pytest.mark.parametrize("known", ["en", "es", "pt", None])
def test_no_opening_is_given_a_wrong_language(
    text: str, language: str, heard: str | None, known: str | None
) -> None:
    choice = ReplyLanguage()
    choice.note_known_language(known)
    told = choice.note_phrase(text, heard)
    assert choice.unsure or told == language


@pytest.mark.parametrize("known", ["es", None])
def test_the_conversation_takes_the_language_the_model_answered_in(known: str | None) -> None:
    choice = ReplyLanguage()
    choice.note_known_language(known)
    choice.note_phrase("E aí, Luna?", "es")
    assert choice.unsure
    assert choice.follow_words == follow_words_note(known)
    choice.note_reply("pt")
    assert choice.language == "pt"
    assert not choice.unsure
    assert choice.note_phrase("Tô mal.", "pt") == "pt"


def test_an_unclear_message_wrongly_heard_does_not_change_an_ongoing_conversation() -> None:
    choice = ReplyLanguage(initial="pt", established=True)
    assert choice.note_phrase("E aí, Luna?", "es") == "pt"
    assert choice.note_phrase("Vamos conversar?", "es") == "pt"


@pytest.mark.parametrize("known", ["en", "es", "pt"])
@pytest.mark.parametrize("heard", ["en", "es", "it", None])
def test_a_companions_name_alone_follows_the_person_until_they_say_more(known: str, heard: str | None) -> None:
    choice = ReplyLanguage()
    choice.note_known_language(known)
    assert choice.note_phrase("Luna?", heard) == known
    assert not choice.unsure
    assert choice.note_phrase("Hoje eu não dormi nada bem.", "pt") == "pt"


def test_recent_conversations_say_more_than_the_language_of_the_app() -> None:
    choice = ReplyLanguage()
    choice.note_known_language("pt")
    choice.note_known_language("es")
    assert choice.note_phrase("Luna?") == "pt"


def test_a_chosen_language_is_never_left_to_the_words() -> None:
    choice = ReplyLanguage()
    choice.set_pin("es")
    assert choice.note_phrase("E aí, Luna?") == "es"
    assert not choice.unsure


def test_an_ongoing_conversation_switches_with_the_first_whole_sentence() -> None:
    choice = ReplyLanguage(initial="en", established=True)
    assert choice.note_phrase("Estou bem.", "pt") == "en"
    assert choice.note_phrase("Estou bem, só um pouco cansada.", "pt") == "pt"


@pytest.mark.parametrize("text", ["Ok", "…", "Sim", "E aí?"])
def test_words_that_do_not_say_follow_what_the_person_is_known_to_use(text: str) -> None:
    choice = ReplyLanguage()
    choice.note_known_language("pt")
    choice.note_known_language("en")
    choice.note_known_language("it")
    assert choice.note_phrase(text) == "pt"


def test_what_the_person_is_known_to_use_never_outweighs_their_words() -> None:
    for text, language in [("Good morning", "en"), ("I'm fine", "en"), ("Hola, ¿cómo estás?", "es")]:
        choice = ReplyLanguage()
        choice.note_known_language("pt")
        told = choice.note_phrase(text)
        assert choice.unsure or told == language
        choice.note_reply(language)
        choice.note_known_language("pt")
        assert choice.language == language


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


def test_preload_builds_both_detectors_with_models_in_memory() -> None:
    """P1-b: preload builds the detectors so detects never read disk on the loop.

    If the build order changed (e.g. a detector skipped), a later reply would
    repopulate it lazily — on the event loop — and reintroduce the 5s stall.
    """
    preload_language_models()
    # Both paths must still return honest tags after a prewarmed build.
    assert label_language("Ich möchte wissen, was du darüber denkst.", "pt") == "de"
    assert label_language("Hoje foi um dia bem longo no trabalho.", "en") == "pt"
    assert dominant_language("Hoy fue un día muy largo.", "en") == "es"


# --- es/pt cognates: a segmenter split never outvotes the whole utterance ---
# Field defect 2026-12-10: in a Portuguese session the owner said the first
# sentence below; lingua's segmenter tagged its opening "Não, acho que vai--
# ela vai instalar" as Spanish (7 words vs 5), the reply language flipped and
# Nico answered in Spanish, though the utterance as a whole scores pt 0.94.

PORTUGUESE_WITH_SPANISH_COGNATES = [
    "Não, acho que vai-- ela vai instalar daqui a pouco, já, já.",
    "Agora só tá faltandooo instalar aaa PWA.",
    "MyPhone. Más pelo navegador está funcionando direitinho.",
    "Eu acho que vou instalar isso agora no celular.",
    "Mas o problema é que ela não quer conversar.",
    "Tá, mas pelo navegador está funcionando.",
    "Ela vai instalar o programa no computador hoje.",
    "Acho que vai dar tudo certo, mas ela está preocupada.",
    "Ééé, não sei, talvez mais tarde.",
    "Pois, acho que tens razão, vou falar com ela.",
    "A minha mãe está no hospital desde ontem.",
]

SPANISH_WITH_PORTUGUESE_COGNATES = [
    "Perfecto, entonces queda pendiente para cuando ella lo haga.",
    "Creo que voy a instalar esto en el teléfono ahora.",
    "No, para mí está funcionando bien.",
    "Che, la verdad que no sé qué hacer con esto.",
    "Ella va a instalar la aplicación más tarde.",
    "Vos sabés que mañana tengo una reunión importante.",
    "Mi madre está en el hospital desde ayer.",
    "Pues nada, que mañana lo hablamos tranquilamente, vale?",
    "Ehh, no sé, tal vez más tarde.",
    "No, ella va a instalar más tarde, cuando llegue a casa.",
]


@pytest.mark.parametrize("text", PORTUGUESE_WITH_SPANISH_COGNATES)
@pytest.mark.parametrize("current", ["pt", "es", "en"])
def test_portuguese_with_spanish_cognates_is_portuguese(text: str, current: str) -> None:
    assert dominant_language(text, current) == "pt"


@pytest.mark.parametrize("text", PORTUGUESE_WITH_SPANISH_COGNATES)
def test_portuguese_with_spanish_cognates_keeps_a_portuguese_session(text: str) -> None:
    choice = ReplyLanguage(initial="pt", established=True)
    assert choice.note_phrase(text) == "pt"


@pytest.mark.parametrize("text", SPANISH_WITH_PORTUGUESE_COGNATES)
@pytest.mark.parametrize("current", ["pt", "es", "en"])
def test_spanish_with_portuguese_cognates_is_spanish(text: str, current: str) -> None:
    assert dominant_language(text, current) == "es"


@pytest.mark.parametrize("text", SPANISH_WITH_PORTUGUESE_COGNATES)
def test_spanish_with_portuguese_cognates_switches_a_portuguese_session(text: str) -> None:
    choice = ReplyLanguage(initial="pt", established=True)
    assert choice.note_phrase(text) == "es"


_FULL_SENTENCES = {
    "pt": "Não, acho que vai-- ela vai instalar daqui a pouco, já, já.",
    "es": "Che, la verdad que no sé qué hacer con esto.",
    "en": "I think I'll install it on my phone later today.",
}


@pytest.mark.parametrize(
    ("before", "after"),
    [("pt", "es"), ("es", "pt"), ("pt", "en"), ("en", "pt"), ("en", "es"), ("es", "en")],
)
def test_a_deliberate_switch_lands_on_the_first_full_sentence(before: str, after: str) -> None:
    choice = ReplyLanguage(initial=before, established=True)
    assert choice.note_phrase(_FULL_SENTENCES[before]) == before
    assert choice.note_phrase(_FULL_SENTENCES[after]) == after
    assert choice.note_phrase(_FULL_SENTENCES[before]) == before


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Não sei, acho que ela vai instalar the app later tonight", "pt"),
        ("Yeah, so basically eu acho que ela vai instalar daqui a pouco", "pt"),
        ("I mean, não, acho que vai-- ela vai instalar daqui a pouco, já, já.", "pt"),
        ("I told her, mira, no sé qué hacer con esto, honestly", "es"),
        ("Honestly I don't know, acho que vai dar certo", "pt"),
        ("I think it's fine, honestly, I just need to sleep a bit more, pero bueno", "en"),
        ("My sister says she will install it soon, acho que vai dar certo", "en"),
    ],
)
@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_code_switched_english_still_counts_against_the_spanish_or_portuguese_words(
    text: str, expected: str, current: str,
) -> None:
    assert dominant_language(text, current) == expected


@pytest.mark.parametrize("current", ["en", "es", "pt"])
def test_an_even_english_and_portuguese_mix_keeps_current(current: str) -> None:
    assert dominant_language("Hoje eu estou bem cansado, but I guess it's fine", current) == current


# --- Field defect 2026-12-28: short PT/ES turns with fillers or weak lingua margins ---
# In a live Portuguese session on staging, the user said "Ah, ela fala fácil." (heard="pt").
# lingua scored es=0.5005 vs pt=0.4986 (margin 0.0019, below _WEAK_CONFIDENCE 0.70), and
# counting "Ah" as a 4th word bypassed MIN_WORDS_TO_SWITCH and flipped the reply language
# to Spanish. Vocal fillers must not count as switch words or bias lingua, and low-confidence
# ties must never flip an established conversation.

_SHORT_PORTUGUESE_IN_PORTUGUESE_SESSION = [
    "Ah, ela fala fácil.",
    "Ah, claro que pode.",
    "Ah, ela está aqui.",
    "Ah, ela está mal.",
    "Ah, parece bem legal.",
    "Ah, nada de especial.",
    "Ah, ela fica calma.",
    "Ah, ela é calma.",
    "Ah, ela anda cansada.",
    "Eh, ela fala fácil.",
    "Acho que está difícil.",
    "Parece que está normal.",
]

_SHORT_SPANISH_IN_SPANISH_SESSION = [
    "Ah, él está calmo.",
    "Ah, ella habla fácil.",
    "Ah, todo normal aquí.",
]


@pytest.mark.parametrize("text", _SHORT_PORTUGUESE_IN_PORTUGUESE_SESSION)
@pytest.mark.parametrize("heard", ["pt", None])
def test_short_portuguese_turns_with_fillers_or_weak_margins_never_flip_to_spanish(
    text: str, heard: str | None,
) -> None:
    choice = ReplyLanguage(initial="pt", established=True)
    assert choice.note_phrase(text, heard) == "pt"


@pytest.mark.parametrize("text", _SHORT_SPANISH_IN_SPANISH_SESSION)
@pytest.mark.parametrize("heard", ["es", None])
def test_short_spanish_turns_with_fillers_never_flip_to_portuguese(
    text: str, heard: str | None,
) -> None:
    choice = ReplyLanguage(initial="es", established=True)
    assert choice.note_phrase(text, heard) == "es"


def test_dominant_language_ignores_leading_vocal_filler_on_short_portuguese() -> None:
    assert dominant_language("Ah, ela fala fácil.", "pt") == "pt"
    assert dominant_language("Ah, ela fala fácil.", "es") == "pt"


def test_filler_stripping_preserves_real_spanish_portuguese_and_english_words() -> None:
    # "ahí", "ahora", "ha", "he", "um", "é" are content words, never fillers.
    assert ReplyLanguage(initial="pt", established=True).note_phrase("Ahora hablemos en español.") == "es"
    assert ReplyLanguage(initial="pt", established=True).note_phrase("Él ha estado ahí hoy.") == "es"
    assert ReplyLanguage(initial="es", established=True).note_phrase("Agora vamos falar português.") == "pt"
    assert ReplyLanguage(initial="es", established=True).note_phrase("É um bom dia hoje.") == "pt"
    assert ReplyLanguage(initial="pt", established=True).note_phrase("He said it is fine.") == "en"
    assert dominant_language("É um dia bem difícil.", "en") == "pt"


def test_agreeing_stt_keeps_established_language_when_text_detector_is_uncertain() -> None:
    # Even at 6+ words, if STT acoustics agree with the established language and
    # lingua's confidence is below _WEAK_CONFIDENCE, do not flip on text noise.
    choice = ReplyLanguage(initial="pt", established=True)
    assert choice.note_phrase("No, para mí está funcionando bien.", heard="pt") == "pt"
    # When STT hears Spanish (or is absent, as in typed chat), the 6-word Spanish sentence switches.
    assert choice.note_phrase("No, para mí está funcionando bien.", heard="es") == "es"


