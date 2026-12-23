from dataclasses import dataclass

import pytest

from therapy.perception.stt import clamp_language, is_supported, plausible_segment
from therapy.speech.tts import VOICE_BY_LANGUAGE, voice_for


def test_clamp_language() -> None:
    assert clamp_language("es", "en") == "es"
    assert clamp_language("pt-BR", "en") == "pt"
    assert clamp_language("fr", "es") == "es"  # unsupported → fallback
    assert clamp_language(None, "pt") == "pt"


def test_is_supported() -> None:
    assert is_supported("es")
    assert is_supported("pt-BR")
    assert not is_supported("ko")
    assert not is_supported(None)


def test_plausible_segment_rejects_hallucination_signatures() -> None:
    """The rule is Whisper's conjunction: both measures, or the segment stands.

    The two together are the hallucination signature ("뵐게요. 뵐게요. 뵐게요." —
    the decoder loses confidence at the same time as it hears no speech).
    Either one alone is ordinary: people go quiet mid-sentence, and a low
    logprob on its own tells Whisper to re-decode hotter, not to delete.
    """
    ok = {"no_speech_prob": 0.1, "avg_logprob": -0.4}
    assert plausible_segment(**ok)
    assert not plausible_segment(**{**ok, "no_speech_prob": 0.9, "avg_logprob": -1.6})
    # Each alone must not condemn — this is where the false positive lived.
    assert plausible_segment(**{**ok, "avg_logprob": -1.6})
    assert plausible_segment(**{**ok, "no_speech_prob": 0.9})


@dataclass(frozen=True)
class _Segment:
    no_speech_prob: float
    avg_logprob: float
    text: str = "some words"


@pytest.mark.parametrize(("segments", "quality"), [
    ([], "empty"),
    ([_Segment(0.05, -0.1, " ")], "empty"),
    ([_Segment(0.9, -1.9)], "empty"),
    ([_Segment(0.7, -0.1)], "low"),
    ([_Segment(0.05, -0.91)], "low"),
    ([_Segment(0.05, -1.21), _Segment(0.05, -0.1)], "mixed"),
    ([_Segment(0.7, -0.1), _Segment(0.05, -0.1)], "mixed"),
    ([_Segment(0.05, -1.1), _Segment(0.05, -0.75)], "mixed"),
    ([_Segment(0.7, -0.1), _Segment(0.05, -0.91)], "low"),
    ([_Segment(0.6, -0.9)], "high"),
], ids=["empty", "whitespace", "rejected", "no_speech", "mean", "min", "one_part", "mean_of_parts", "every_part", "high"])
def test_whisper_quality_is_distinct_from_the_decision_to_keep_words(
    segments: list[_Segment], quality: str,
) -> None:
    from therapy.perception.stt import classify_whisper_quality

    assert classify_whisper_quality(segments) == quality


def test_voice_map_covers_all_languages(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(VOICE_BY_LANGUAGE) == {"en", "es", "pt"}
    for lang in VOICE_BY_LANGUAGE:
        assert voice_for(lang)
    monkeypatch.setenv("THERAPY_VOICE_ES", "em_alex")
    assert voice_for("es") == "em_alex"


def test_genuine_foreign_speech_vs_hallucination() -> None:
    from therapy.perception.stt import genuine_foreign_speech

    # Plausible German decode: the user really speaks German — transcribe
    # honestly, never silently re-decode (whisper would translate it).
    assert genuine_foreign_speech("de", "Hallo, wie geht's dir?")
    # Unsupported detection whose decode died in the filter: hallucination.
    assert not genuine_foreign_speech("ko", "")
    # Supported languages take the normal path.
    assert not genuine_foreign_speech("es", "Hola, ¿cómo estás?")
    assert not genuine_foreign_speech(None, "whatever")


def test_active_speech_seconds_strips_leading_and_trailing_silence() -> None:
    import math

    import numpy as np

    from therapy.perception.stt import active_speech_seconds

    lead = np.zeros(8_000, dtype=np.int16).tobytes()
    speech = np.full(int(4.59 * 16_000), 600, dtype=np.int16).tobytes()
    tail = np.zeros(24_000, dtype=np.int16).tobytes()
    assert math.isclose(active_speech_seconds(lead + speech + tail), 4.59, abs_tol=1e-3)
    assert active_speech_seconds(np.zeros(16_000, dtype=np.int16).tobytes()) == 0.0
    assert active_speech_seconds(b"") == 0.0


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("Hablemos en español", True),
        ("Podemos hablar en español", True),
        ("Cambia a español", True),
        ("Let's switch to English", True),
        ("Let's talk in English", True),
        ("Switch to Spanish", True),
        ("Podemos falar em português", True),
        ("Vamos falar em português", True),
        ("Fala em português", True),
        ("Español, por favor", True),
        ("English, please", True),
        ("Eh, mm, se carrega.", False),
        ("Y cuando estoy cansado, eh, estoy cansado, tipo.", False),
        ("Vos para otro lugar.", False),
        ("Él habla español muy bien.", False),
        ("I had a rough day at work", False),
    ],
)
def test_explicit_language_switch_matches_switch_requests_only(phrase: str, expected: bool) -> None:
    from therapy.perception.stt import explicit_language_switch

    assert explicit_language_switch(phrase) is expected


def test_evaluate_language_flip_covers_close_distant_low_prob_and_consecutive_rules() -> None:
    from therapy.perception.stt import (
        LanguageFlipDecision,
        evaluate_language_flip,
        should_keep_anchored_redecode,
    )

    # Short PT -> ES flip with strong Spanish text (field turn 393) triggers redecode and arms pending flip.
    turn_393 = evaluate_language_flip(
        current_language="pt",
        detected_language="es",
        language_probability=1.0,
        text="Y cuando estoy cansado, eh, estoy cansado, tipo.",
        speech_seconds=4.59,
        text_language="es",
        text_confidence=0.89,
        language_established=True,
        pending_flip=None,
    )
    assert turn_393 == LanguageFlipDecision("redecode", next_pending_flip="es", strong_pass1_text=True)

    # Weak cognate follow-up (field turn 394) does NOT confirm the pending flip; still redecodes.
    turn_394 = evaluate_language_flip(
        current_language="pt",
        detected_language="es",
        language_probability=1.0,
        text="Vos para otro lugar.",
        speech_seconds=2.50,
        text_language="es",
        text_confidence=0.66,
        language_established=True,
        pending_flip="es",
    )
    assert turn_394 == LanguageFlipDecision("redecode", next_pending_flip=None, strong_pass1_text=False)

    # Second consecutive strong Spanish turn confirms the intentional switch.
    second_es = evaluate_language_flip(
        current_language="pt",
        detected_language="es",
        language_probability=1.0,
        text="Necesito hablar contigo.",
        speech_seconds=3.0,
        text_language="es",
        text_confidence=0.89,
        language_established=True,
        pending_flip="es",
    )
    assert second_es == LanguageFlipDecision("accept", next_pending_flip=None, strong_pass1_text=True)

    # Distant pair (PT -> EN) switches immediately on a short clear sentence.
    short_en = evaluate_language_flip(
        current_language="pt",
        detected_language="en",
        language_probability=1.0,
        text="I had a rough day at work",
        speech_seconds=2.5,
        text_language="en",
        text_confidence=0.96,
        language_established=True,
        pending_flip=None,
    )
    assert short_en.action == "accept"

    # Shared filler alone keeps current language without re-decoding.
    filler = evaluate_language_flip(
        current_language="pt",
        detected_language="en",
        language_probability=1.0,
        text="Ok.",
        speech_seconds=0.8,
        text_language="en",
        text_confidence=0.84,
        language_established=True,
        pending_flip=None,
    )
    assert filler.action == "keep_current"

    # Recogniser that ignores language hints (Parakeet) keeps current without wasting a re-decode.
    parakeet = evaluate_language_flip(
        current_language="pt",
        detected_language="es",
        language_probability=1.0,
        text="Vos para otro lugar.",
        speech_seconds=2.5,
        text_language="es",
        text_confidence=0.66,
        language_established=True,
        pending_flip=None,
        can_redecode_anchored=False,
    )
    assert parakeet.action == "keep_current"

    # Low probability (<= 0.5) on a longer flip still re-decodes anchored.
    low_prob = evaluate_language_flip(
        current_language="pt",
        detected_language="es",
        language_probability=0.45,
        text="Hoy fue un día muy largo en el trabajo.",
        speech_seconds=8.0,
        text_language="es",
        text_confidence=0.92,
        language_established=True,
        pending_flip=None,
    )
    assert low_prob.action == "redecode"

    # should_keep_anchored_redecode drops empty redecodes and strong target-language redecodes.
    assert should_keep_anchored_redecode(
        "E quando tô cansado, tipo.",
        current_language="pt",
        detected_language="es",
        redecode_text_language="pt",
        redecode_text_confidence=0.83,
        pass1_probability=1.0,
    )
    assert not should_keep_anchored_redecode(
        "",
        current_language="pt",
        detected_language="es",
        redecode_text_language=None,
        redecode_text_confidence=0.0,
        pass1_probability=1.0,
    )
    assert not should_keep_anchored_redecode(
        "¿Cómo estás hoy?",
        current_language="pt",
        detected_language="es",
        redecode_text_language="es",
        redecode_text_confidence=0.96,
        pass1_probability=1.0,
    )
