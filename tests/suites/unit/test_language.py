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


@pytest.mark.parametrize(
    ("no_speech_prob", "avg_logprob", "compression_ratio", "plausible"),
    [
        (0.6, -1.2, 2.4, True),
        (0.1, -1.6, 1.0, False),
        (0.847, -0.923, 1.0, False),
        (0.860, -0.2, 1.0, False),
        (0.1, -0.4, 3.1, False),
    ],
)
def test_plausible_segment_rejects_each_hallucination_signal(
    no_speech_prob: float, avg_logprob: float, compression_ratio: float, plausible: bool
) -> None:
    assert (
        plausible_segment(no_speech_prob, avg_logprob, compression_ratio) is plausible
    )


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
