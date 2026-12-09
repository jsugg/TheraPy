"""Offline STT repetition benchmark. No model loading or live requests.

Input hypotheses must come from a separate decoder run. Synthetic fixtures test
this scorer, not Whisper accuracy. Sentences are explicit reference spans, so
punctuation changes cannot erase an occurrence. A minimum-edit alignment marks
an occurrence missing when more than half its words are deleted. Substitutions
remain word errors. Deletion-only alignment ties prefer intact sentence spans
when those spans reconstruct the complete hypothesis. Loss can still be assigned
to either identical occurrence; the aggregate collapse count is the useful measure.

Run with --transcripts hypotheses.json and optionally --options decoder.json.
The command emits deterministic JSON and exits 1 on sentence loss or excess
repetition. Compression ratio is never used to discard transcript text.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from jiwer import process_words

from scripts.observability.evaluate_speech import normalize_transcript
from therapy.perception.stt import SUPPORTED_LANGUAGES
from therapy.perception.whisper_options import validate_whisper_options

NORMALIZATION_ID = "nfc+lowercase-strip-unicode-punctuation-v1"
DEFAULT_CASES = Path(__file__).resolve().parents[1] / "fixtures/stt_repeats.json"


@dataclass(frozen=True)
class SentenceScore:
    reference: str
    deleted_words: int
    missing: bool


@dataclass(frozen=True)
class Summary:
    reference_words: int
    substitutions: int
    deletions: int
    insertions: int
    wer: float
    repeat_collapses: int
    extra_repeats: int
    sentences_missing: int


@dataclass(frozen=True)
class TranscriptScore(Summary):
    hypothesis: str
    sentences: tuple[SentenceScore, ...]


@dataclass(frozen=True)
class Case:
    id: str
    language: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class CaseScore:
    id: str
    language: str
    missing_decode: bool
    score: TranscriptScore


@dataclass(frozen=True)
class BenchmarkScore:
    cases: tuple[CaseScore, ...]
    total: Summary
    by_language: dict[str, Summary]


def _normalize(text: str) -> str:
    return normalize_transcript(unicodedata.normalize("NFC", text))


def _occurrences(words: list[str], phrase: list[str]) -> int:
    count = 0
    index = 0
    while index <= len(words) - len(phrase):
        if words[index : index + len(phrase)] == phrase:
            count += 1
            index += len(phrase)
        else:
            index += 1
    return count


def _whole_sentence_losses(
    sentences: Sequence[str], words: list[str]
) -> tuple[bool, ...] | None:
    """Resolve deletion-only alignment ties using exact surviving sentence spans."""
    paths: dict[int, tuple[bool, ...]] = {0: ()}
    for sentence in sentences:
        tokens = sentence.split()
        following = {position: path + (True,) for position, path in paths.items()}
        for position, path in paths.items():
            end = position + len(tokens)
            if words[position:end] == tokens:
                following[end] = path + (False,)
        paths = following
    return paths.get(len(words))


def score_transcript(sentences: Sequence[str], hypothesis: str) -> TranscriptScore:
    """Score the complete transcript without editing or deduplicating its text."""
    normalized = [_normalize(sentence) for sentence in sentences]
    if not normalized or any(not sentence for sentence in normalized):
        raise ValueError("every reference sentence must contain words")
    alignment = process_words(" ".join(normalized), _normalize(hypothesis))
    deleted = {
        index
        for chunk in alignment.alignments[0]
        if chunk.type == "delete"
        for index in range(chunk.ref_start_idx, chunk.ref_end_idx)
    }
    whole_losses = (
        _whole_sentence_losses(normalized, alignment.hypotheses[0])
        if alignment.deletions
        and not alignment.substitutions
        and not alignment.insertions
        else None
    )
    counts = Counter(normalized)
    offset = 0
    occurrences: list[SentenceScore] = []
    collapses = 0
    for sentence, text in zip(sentences, normalized, strict=True):
        word_count = len(text.split())
        lost = sum(index in deleted for index in range(offset, offset + word_count))
        if whole_losses is not None:
            lost = word_count if whole_losses[len(occurrences)] else 0
        missing = lost * 2 > word_count
        occurrences.append(SentenceScore(sentence, lost, missing))
        if missing and counts[text] > 1:
            collapses += 1
        offset += word_count
    reference_words = alignment.references[0]
    hypothesis_words = alignment.hypotheses[0]
    extras = sum(
        max(
            0,
            _occurrences(hypothesis_words, sentence.split())
            - _occurrences(reference_words, sentence.split()),
        )
        for sentence in counts
    )
    return TranscriptScore(
        reference_words=len(reference_words),
        substitutions=alignment.substitutions,
        deletions=alignment.deletions,
        insertions=alignment.insertions,
        wer=alignment.wer,
        repeat_collapses=collapses,
        extra_repeats=extras,
        sentences_missing=sum(sentence.missing for sentence in occurrences),
        hypothesis=hypothesis,
        sentences=tuple(occurrences),
    )


def _summary(scores: Sequence[TranscriptScore]) -> Summary:
    words = sum(score.reference_words for score in scores)
    substitutions = sum(score.substitutions for score in scores)
    deletions = sum(score.deletions for score in scores)
    insertions = sum(score.insertions for score in scores)
    return Summary(
        reference_words=words,
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        wer=(substitutions + deletions + insertions) / words,
        repeat_collapses=sum(score.repeat_collapses for score in scores),
        extra_repeats=sum(score.extra_repeats for score in scores),
        sentences_missing=sum(score.sentences_missing for score in scores),
    )


def benchmark(cases: Sequence[Case], transcripts: Mapping[str, str]) -> BenchmarkScore:
    """Score one decoder arm with corpus WER weighted by reference words."""
    ids = {case.id for case in cases}
    if not cases or len(ids) != len(cases):
        raise ValueError("cases must be nonempty with unique ids")
    if unknown := transcripts.keys() - ids:
        raise ValueError(f"unknown transcript ids: {sorted(unknown)}")
    rows = tuple(
        CaseScore(
            case.id,
            case.language,
            case.id not in transcripts,
            score_transcript(case.sentences, transcripts.get(case.id, "")),
        )
        for case in cases
    )
    return BenchmarkScore(
        cases=rows,
        total=_summary([row.score for row in rows]),
        by_language={
            language: _summary([row.score for row in rows if row.language == language])
            for language in sorted({case.language for case in cases})
        },
    )


def benchmark_decoder(
    cases: Sequence[Case],
    decode: Callable[[Case, Mapping[str, object]], str],
    options: Mapping[str, object] | None = None,
) -> BenchmarkScore:
    """Run one arm through a supplied stub or cached decoder; never load a model."""
    validated = validate_whisper_options(options if options is not None else {})
    return benchmark(cases, {case.id: decode(case, dict(validated)) for case in cases})


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return cast(dict[str, object], value)


def load_cases(path: Path) -> tuple[Case, ...]:
    """Load explicit synthetic sentence spans, rejecting incomplete corpus entries."""
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("expected a nonempty list of cases")
    cases: list[Case] = []
    for item in cast(list[object], raw):
        row = _object(item)
        case_id, language, sentences = (
            row.get("id"),
            row.get("language"),
            row.get("sentences"),
        )
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case id must be nonempty")
        if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
            raise ValueError("case language must be en, es or pt")
        if not isinstance(sentences, list) or not sentences:
            raise ValueError("sentences must be a nonempty list")
        text: list[str] = []
        for sentence in cast(list[object], sentences):
            if not isinstance(sentence, str) or not _normalize(sentence):
                raise ValueError("every sentence must contain words")
            text.append(sentence)
        cases.append(Case(case_id, language, tuple(text)))
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("duplicate case ids")
    return tuple(cases)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--options", type=Path)
    args = parser.parse_args(argv)
    cases_path = cast(Path, args.cases)
    transcripts_path = cast(Path, args.transcripts)
    options_path = cast(Path | None, args.options)
    try:
        raw_options: object = (
            json.loads(options_path.read_text(encoding="utf-8")) if options_path else {}
        )
        options = validate_whisper_options(_object(raw_options))
        raw_transcripts: object = json.loads(
            transcripts_path.read_text(encoding="utf-8")
        )
        transcripts: dict[str, str] = {}
        for key, value in _object(raw_transcripts).items():
            if not isinstance(value, str):
                raise ValueError(f"transcript {key} must be a string")
            transcripts[key] = value
        result = benchmark(load_cases(cases_path), transcripts)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "schema": "stt-repeat-benchmark-v1",
                "synthetic_only": True,
                "normalization": NORMALIZATION_ID,
                "decoder_options_declared": options,
                "score": asdict(result),
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )
    return int(result.total.sentences_missing > 0 or result.total.extra_repeats > 0)


if __name__ == "__main__":
    raise SystemExit(main())
