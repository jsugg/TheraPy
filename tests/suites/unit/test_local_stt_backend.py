"""THERAPY_STT_LOCAL picks the local recogniser; Parakeet keeps Whisper's DecodedUtterance contract."""

import sys
import types

import numpy as np
import pytest

from therapy.dialogue.language_choice import utterance_language
from therapy.inference.types import DecodedUtterance
from therapy.perception.stt import local_stt_backend, parakeet_quantization


class _Model:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[np.ndarray, int]] = []

    def recognize(self, waveform: np.ndarray, *, sample_rate: int) -> str:
        self.calls.append((waveform, sample_rate))
        return self.text


def _pcm(peak: int, samples: int = 16000) -> bytes:
    signal = np.zeros(samples, dtype=np.int16)
    signal[samples // 2] = peak
    return signal.tobytes()


def _decoder(model: _Model):
    from therapy.integrations.parakeet_stt import parakeet_decoder

    return parakeet_decoder(model)


@pytest.fixture
def fake_onnx_asr(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    loads: list[dict[str, object]] = []
    module = types.ModuleType("onnx_asr")

    def load_model(name: str, **kwargs: object) -> _Model:
        loads.append({"name": name, **kwargs})
        return _Model("hola")

    module.load_model = load_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnx_asr", module)
    return loads


# --- selection ------------------------------------------------------------


def test_whisper_is_the_default_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THERAPY_STT_LOCAL", raising=False)
    assert local_stt_backend() == "whisper"


@pytest.mark.parametrize("value", ["parakeet", " Parakeet ", "PARAKEET"])
def test_parakeet_is_selected_by_name(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("THERAPY_STT_LOCAL", value)
    assert local_stt_backend() == "parakeet"


def test_an_unknown_backend_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_STT_LOCAL", "parakeat")
    with pytest.raises(ValueError, match="THERAPY_STT_LOCAL"):
        local_stt_backend()


def test_fp32_is_the_default_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THERAPY_PARAKEET_QUANTIZATION", raising=False)
    assert parakeet_quantization() == "fp32"


def test_int8_and_unknown_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_PARAKEET_QUANTIZATION", "int8")
    assert parakeet_quantization() == "int8"
    monkeypatch.setenv("THERAPY_PARAKEET_QUANTIZATION", "int4")
    with pytest.raises(ValueError, match="THERAPY_PARAKEET_QUANTIZATION"):
        parakeet_quantization()


def test_load_stt_decoder_dispatches_to_parakeet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.integrations import parakeet_stt
    from therapy.integrations.pipecat import pipeline

    sentinel = object()
    monkeypatch.setenv("THERAPY_STT_LOCAL", "parakeet")
    monkeypatch.setattr(parakeet_stt, "load_parakeet_decoder", lambda: sentinel)

    def whisper_loaded() -> None:
        raise AssertionError("Whisper loaded although parakeet was selected")

    monkeypatch.setattr(pipeline, "MultilingualWhisperSTTService", whisper_loaded)
    assert pipeline.load_stt_decoder() is sentinel


def test_load_stt_decoder_keeps_whisper_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.integrations import parakeet_stt
    from therapy.integrations.pipecat import pipeline

    class WhisperLoaded(Exception):
        pass

    def whisper_loaded() -> None:
        raise WhisperLoaded

    def parakeet_loaded() -> None:
        raise AssertionError("Parakeet loaded although whisper is the default")

    monkeypatch.delenv("THERAPY_STT_LOCAL", raising=False)
    monkeypatch.setattr(parakeet_stt, "load_parakeet_decoder", parakeet_loaded)
    monkeypatch.setattr(pipeline, "MultilingualWhisperSTTService", whisper_loaded)
    with pytest.raises(WhisperLoaded):
        pipeline.load_stt_decoder()


@pytest.mark.parametrize(
    ("setting", "quantization"), [("int8", "int8"), ("fp32", None)]
)
def test_parakeet_loads_v3_with_the_chosen_weights_and_thread_cap(
    monkeypatch: pytest.MonkeyPatch,
    fake_onnx_asr: list[dict[str, object]],
    setting: str,
    quantization: str | None,
) -> None:
    from therapy.integrations.parakeet_stt import load_parakeet_decoder

    monkeypatch.setenv("THERAPY_PARAKEET_QUANTIZATION", setting)
    monkeypatch.setenv("THERAPY_WHISPER_CPU_THREADS", "3")
    load_parakeet_decoder()
    [load] = fake_onnx_asr
    assert load["name"] == "nemo-parakeet-tdt-0.6b-v3"
    assert load["quantization"] == quantization
    options = load["sess_options"]
    assert options.intra_op_num_threads == 3  # type: ignore[attr-defined]


def test_parakeet_without_its_extra_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.integrations.parakeet_stt import load_parakeet_decoder

    monkeypatch.setitem(sys.modules, "onnx_asr", None)
    with pytest.raises(ImportError, match="--extra parakeet"):
        load_parakeet_decoder()


# --- contract -------------------------------------------------------------


@pytest.mark.parametrize("peak", [0, 1, 149, -149])
def test_a_silent_clip_is_never_handed_to_the_model(peak: int) -> None:
    model = _Model("thank you")
    decode = _decoder(model)(_pcm(peak), 0.6, None)
    assert model.calls == []
    assert decode == DecodedUtterance(
        text="",
        language=None,
        language_probability=0.0,
        segments=0,
        implausible=0,
        rejected=False,
    )


@pytest.mark.parametrize("peak", [150, -150, 32767])
def test_a_clip_at_the_threshold_is_decoded(peak: int) -> None:
    model = _Model("Hola, Luna.")
    _decoder(model)(_pcm(peak), 0.6, None)
    [(waveform, rate)] = model.calls
    assert rate == 16000
    assert waveform.dtype == np.float32
    assert waveform.size == 16000
    assert waveform[8000] == np.float32(peak / 32768.0)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Hoy quiero hablar un rato de cómo me fue en el trabajo.", "es"),
        ("I talked to my boss on Wednesday, and it went better than I thought.", "en"),
        (
            "Hoje eu quero conversar um pouco sobre como foi o meu dia no trabalho.",
            "pt",
        ),
        (
            "Você não vai acreditar, a gente foi pra praia e choveu o fim de semana inteiro.",
            "pt",
        ),
    ],
)
def test_speech_carries_the_language_of_its_words(text: str, language: str) -> None:
    decode = _decoder(_Model(f"  {text} "))(_pcm(3000), 0.55, None)
    assert decode.text == text
    assert decode.language == language
    assert 0.5 < decode.language_probability <= 1.0
    assert (
        decode.segments,
        decode.implausible,
        decode.rejected,
        decode.rejected_by,
    ) == (1, 0, False, ())
    assert decode.no_speech_threshold == 0.55


def test_a_named_language_is_the_language_returned() -> None:
    decode = _decoder(_Model("Sí, claro."))(_pcm(3000), 0.6, "pt")
    assert (decode.language, decode.language_probability) == ("pt", 1.0)


def test_a_named_language_survives_no_words() -> None:
    decode = _decoder(_Model(""))(_pcm(3000), 0.6, "es")
    assert (
        decode.text,
        decode.language,
        decode.language_probability,
        decode.segments,
    ) == ("", "es", 1.0, 0)


def test_no_words_is_an_empty_decode() -> None:
    decode = _decoder(_Model("   "))(_pcm(3000), 0.6, None)
    assert (
        decode.text,
        decode.language,
        decode.language_probability,
        decode.segments,
    ) == ("", None, 0.0, 0)
    assert not decode.rejected


# --- language of a transcript ---------------------------------------------


@pytest.mark.parametrize(
    ("text", "language"),
    [
        (
            "Hoy tuve la reunión con todo el equipo y la verdad, it went much better than I expected.",
            "es",
        ),
        (
            "I've been thinking a lot about my grandmother this week, especially the Sunday lunches, extraño mucho ir a su casa.",
            "en",
        ),
        (
            "Mañana tengo una call temprano con el cliente y después un deadline, así que me voy a dormir ya.",
            "es",
        ),
        ("Okay, thanks.", "en"),
        ("Sí, claro.", "es"),
        ("Não consigo dormir de novo, já são quase duas da manhã.", "pt"),
    ],
)
def test_utterance_language_follows_the_majority_of_words(
    text: str, language: str
) -> None:
    code, probability = utterance_language(text)
    assert code == language
    assert 0.5 < probability <= 1.0


@pytest.mark.parametrize("text", ["", "   ", "…", "42"])
def test_utterance_language_of_nothing_is_unknown(text: str) -> None:
    assert utterance_language(text) == (None, 0.0)
