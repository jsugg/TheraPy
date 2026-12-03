from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tests.scripts.evaluate_stt_repeats import (
    benchmark,
    load_cases,
    main,
    score_transcript,
)
from therapy.perception.whisper_options import validate_whisper_options

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/stt_repeats.json"


@pytest.mark.parametrize(
    ("reference", "hypothesis", "counts", "wer"),
    [
        (("The cat sat.",), "the dog sat", (1, 0, 0), 1 / 3),
        (("The cat sat.",), "the cat", (0, 1, 0), 1 / 3),
        (("The cat sat.",), "the big cat sat", (0, 0, 1), 1 / 3),
        (("One.",), "one two three", (0, 0, 2), 2.0),
        (("No words lost.",), "", (0, 3, 0), 1.0),
        (("É difícil, NÃO?",), "E\u0301 difícil não", (0, 0, 0), 0.0),
        (("sí",), "si", (1, 0, 0), 1.0),
    ],
)
def test_word_error_counts(
    reference: tuple[str, ...],
    hypothesis: str,
    counts: tuple[int, int, int],
    wer: float,
) -> None:
    score = score_transcript(reference, hypothesis)
    assert (score.substitutions, score.deletions, score.insertions) == counts
    assert math.isclose(score.wer, wer)


@pytest.mark.parametrize("sentences", [(), ("",), ("?!",), ("hello", " ")])
def test_empty_reference_is_not_a_speech_case(sentences: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="sentence"):
        score_transcript(sentences, "noise")


@pytest.mark.parametrize(
    "phrase", ["I need time.", "Necesito más tiempo.", "Preciso de mais tempo."]
)
def test_dropped_repetition_is_collapse(phrase: str) -> None:
    score = score_transcript((phrase, phrase, phrase), phrase)
    assert score.repeat_collapses == 2
    assert sum(sentence.missing for sentence in score.sentences) == 2
    assert score.extra_repeats == 0


@pytest.mark.parametrize(
    "phrase",
    ["No, no, I need time!", "No, no, necesito tiempo!", "Não, não, preciso de tempo!"],
)
def test_intentional_emphasis_is_preserved(phrase: str) -> None:
    hypothesis = f"{phrase} {phrase}"
    score = score_transcript((phrase, phrase), hypothesis)
    assert score.repeat_collapses == 0
    assert score.extra_repeats == 0
    assert score.wer == 0
    assert score.hypothesis == hypothesis


def test_non_adjacent_repeat_and_punctuation_changes() -> None:
    score = score_transcript(
        ("I need time.", "Let me think.", "I need time!"),
        "I need time. Let me think.",
    )
    assert score.repeat_collapses == 1


def test_substitution_is_not_sentence_collapse() -> None:
    score = score_transcript(
        ("I need time.", "I need time."), "I need time I want space"
    )
    assert score.repeat_collapses == 0
    assert score.substitutions == 2


def test_partial_sentence_loss_is_reported() -> None:
    score = score_transcript(("I really need more time.",), "I need time")
    assert score.sentences[0].deleted_words == 2
    assert score.sentences[0].missing is False
    assert score.repeat_collapses == 0


def test_excess_repeats_count_only_beyond_reference() -> None:
    score = score_transcript(("I need time.", "I need time."), "I need time. " * 3)
    assert score.extra_repeats == 1
    assert score.repeat_collapses == 0


def test_internal_repeat_does_not_look_like_an_extra_sentence() -> None:
    score = score_transcript(("No.", "No, no."), "No. No, no.")
    assert score.extra_repeats == 0


def test_default_options_preserve_repetition() -> None:
    options = validate_whisper_options({})
    assert options["condition_on_previous_text"] is False
    assert options["repetition_penalty"] == 1.0
    assert options["no_repeat_ngram_size"] == 0
    assert options["compression_ratio_threshold"] == 2.4


def test_beam_comparison_is_allowed() -> None:
    assert validate_whisper_options({"beam_size": 5})["beam_size"] == 5


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("condition_on_previous_text", True),
        ("condition_on_previous_text", 0),
        ("repetition_penalty", 1.2),
        ("repetition_penalty", 0.8),
        ("no_repeat_ngram_size", 3),
        ("no_repeat_ngram_size", False),
        ("compression_ratio_threshold", None),
        ("compression_ratio_threshold", 0),
        ("compression_ratio_threshold", float("inf")),
        ("beam_size", True),
        ("beam_size", 0),
        ("best_of", 1.5),
        ("temperature", []),
        ("temperature", [0, float("nan")]),
        ("temperature", [-0.1]),
        ("temperature", "0.0"),
        ("made_up_option", False),
    ],
)
def test_unsafe_or_invalid_decoder_options_are_rejected(
    key: str, value: object
) -> None:
    with pytest.raises(ValueError, match=key):
        validate_whisper_options({key: value})


def test_multilingual_fixture_arms_detect_only_the_mutant() -> None:
    cases = load_cases(FIXTURES)
    assert {case.language for case in cases} == {"en", "es", "pt"}
    preserved = benchmark(cases, {case.id: " ".join(case.sentences) for case in cases})
    collapsed = benchmark(cases, {case.id: case.sentences[0] for case in cases})
    assert preserved.total.wer == 0
    assert preserved.total.repeat_collapses == 0
    assert collapsed.total.repeat_collapses >= 3
    assert all(score.repeat_collapses > 0 for score in collapsed.by_language.values())
    assert preserved == benchmark(
        cases, {case.id: " ".join(case.sentences) for case in cases}
    )


def test_corpus_wer_is_weighted_by_reference_words() -> None:
    cases = load_cases(FIXTURES)[:2]
    hypotheses = {cases[0].id: "", cases[1].id: " ".join(cases[1].sentences)}
    result = benchmark(cases, hypotheses)
    first_words = len(" ".join(cases[0].sentences).replace(".", "").split())
    assert math.isclose(result.total.wer, first_words / result.total.reference_words)


def test_missing_decode_counts_as_deletions() -> None:
    result = benchmark(load_cases(FIXTURES), {})
    assert result.total.wer == 1
    assert result.total.deletions == result.total.reference_words
    assert all(row.missing_decode for row in result.cases)


def test_unknown_transcript_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        benchmark(load_cases(FIXTURES), {"typo": "hello"})


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"id": "x", "language": "fr", "sentences": ["hello"]}],
        [{"id": "x", "language": "en", "sentences": []}],
        [{"id": "x", "language": "en", "sentences": [12]}],
        [{"id": "x", "language": "en", "sentences": ["hello"]}] * 2,
    ],
)
def test_malformed_corpus_is_rejected(tmp_path: Path, data: object) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="list|language|sentence|duplicate"):
        load_cases(path)


def test_cli_scores_supplied_transcripts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = load_cases(FIXTURES)
    path = tmp_path / "hypotheses.json"
    path.write_text(json.dumps({case.id: " ".join(case.sentences) for case in cases}))
    assert main(["--cases", str(FIXTURES), "--transcripts", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["synthetic_only"] is True
    assert report["normalization"] == "nfc+lowercase-strip-unicode-punctuation-v1"
    assert report["score"]["total"]["wer"] == 0


def test_cli_guard_fails_on_collapsed_transcripts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = load_cases(FIXTURES)
    path = tmp_path / "hypotheses.json"
    path.write_text(json.dumps({case.id: case.sentences[0] for case in cases}))
    assert main(["--transcripts", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["score"]["total"]["repeat_collapses"] > 0


@pytest.mark.parametrize(
    ("hypothesis", "missing"),
    [("I need", False), ("I", True)],
)
def test_sentence_loss_threshold(hypothesis: str, missing: bool) -> None:
    score = score_transcript(("I need more time.",), hypothesis)
    assert score.sentences[0].missing is missing


def test_scalar_temperature_is_allowed() -> None:
    assert validate_whisper_options({"temperature": 0.0})["temperature"] == 0.0


def test_cli_checks_declared_options_before_scoring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = tmp_path / "options.json"
    options.write_text(json.dumps({"condition_on_previous_text": True}))
    with pytest.raises(SystemExit) as raised:
        main(
            ["--transcripts", str(tmp_path / "missing.json"), "--options", str(options)]
        )
    assert raised.value.code == 2
    assert "condition_on_previous_text" in capsys.readouterr().err


def test_cli_records_candidate_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = tmp_path / "options.json"
    options.write_text(json.dumps({"beam_size": 5}))
    transcripts = tmp_path / "hypotheses.json"
    cases = load_cases(FIXTURES)
    transcripts.write_text(
        json.dumps({case.id: " ".join(case.sentences) for case in cases})
    )
    assert main(["--transcripts", str(transcripts), "--options", str(options)]) == 0
    assert (
        json.loads(capsys.readouterr().out)["decoder_options_declared"]["beam_size"]
        == 5
    )


def test_decoder_candidate_settings_reach_the_benchmark() -> None:
    from collections.abc import Mapping

    from tests.scripts.evaluate_stt_repeats import Case, benchmark_decoder

    def decode(case: Case, options: Mapping[str, object]) -> str:
        # This stub represents a candidate that drops repeated sentences.
        if options["beam_size"] == 5:
            return case.sentences[0]
        return " ".join(case.sentences)

    cases = load_cases(FIXTURES)
    baseline = benchmark_decoder(cases, decode)
    candidate = benchmark_decoder(cases, decode, {"beam_size": 5})
    assert baseline.total.repeat_collapses == 0
    assert baseline.total.wer == 0
    assert candidate.total.repeat_collapses == 7
    assert candidate.total.deletions == 29


def test_unsafe_options_are_rejected_before_decoder_runs() -> None:
    from collections.abc import Mapping

    from tests.scripts.evaluate_stt_repeats import Case, benchmark_decoder

    def decode(case: Case, options: Mapping[str, object]) -> str:
        pytest.fail("unsafe options reached decoder")

    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        benchmark_decoder(load_cases(FIXTURES), decode, {"no_repeat_ngram_size": 3})


@pytest.mark.parametrize(
    ("short", "long"),
    [
        ("Go now.", "Go now and call me."),
        ("Ve ahora.", "Ve ahora y llámame."),
        ("Vá agora.", "Vá agora e me ligue."),
    ],
)
def test_shared_prefix_does_not_hide_a_lost_repeat(short: str, long: str) -> None:
    score = score_transcript((short, short, long), f"{short} {long}")
    assert score.repeat_collapses == 1
    assert score.sentences_missing == 1
    assert score.sentences[-1].deleted_words == 0
    assert score.deletions == 2
    assert math.isclose(score.wer, 2 / len(f"{short} {short} {long}".split()))


@pytest.mark.parametrize(
    ("hypothesis", "exit_code", "collapses"),
    [
        ("Go now. Go now and call me.", 1, 1),
        ("Go now. Go now. Go now and call me.", 0, 0),
    ],
)
def test_cli_shared_prefix_repeat_loss(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    hypothesis: str,
    exit_code: int,
    collapses: int,
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "id": "prefix-repeat",
                    "language": "en",
                    "sentences": ["Go now.", "Go now.", "Go now and call me."],
                }
            ]
        )
    )
    transcripts = tmp_path / "transcripts.json"
    transcripts.write_text(json.dumps({"prefix-repeat": hypothesis}))
    assert main(["--cases", str(cases), "--transcripts", str(transcripts)]) == exit_code
    total = json.loads(capsys.readouterr().out)["score"]["total"]
    assert total["repeat_collapses"] == collapses
    assert total["sentences_missing"] == collapses
    assert math.isclose(total["wer"], 2 / 9 if collapses else 0)


@pytest.mark.parametrize(
    "option", ["compression_ratio_threshold", "temperature", "repetition_penalty"]
)
def test_oversized_decoder_integer_is_invalid(option: str) -> None:
    with pytest.raises(ValueError, match=option):
        validate_whisper_options({option: 10**400})


@pytest.mark.parametrize(
    "threshold", [10**400, -(10**400)], ids=["positive", "negative"]
)
def test_cli_rejects_oversized_compression_integer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], threshold: int
) -> None:
    options = tmp_path / "options.json"
    options.write_text(json.dumps({"compression_ratio_threshold": threshold}))
    with pytest.raises(SystemExit) as raised:
        main(
            ["--transcripts", str(tmp_path / "missing.json"), "--options", str(options)]
        )
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert "compression_ratio_threshold" in captured.err
    assert captured.out == ""
