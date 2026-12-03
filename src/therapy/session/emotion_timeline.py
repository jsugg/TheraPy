"""Session emotion projections and an append-only archive re-analysis hook."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from therapy.perception.emotion_adapter import TurnEmotion, TurnEmotionAdapter
from therapy.perception.emotion_mapping import EmotionMapping, ProductEmotion


@dataclass(frozen=True)
class SessionTurn:
    turn_id: str
    transcript: str
    language: str
    modality: Literal["voice", "text"]


@dataclass(frozen=True)
class TimelineEntry:
    turn: SessionTurn
    readings: tuple[TurnEmotion, ...]
    emotion: ProductEmotion | None


@dataclass(frozen=True)
class EmotionTimeline:
    entries: tuple[TimelineEntry, ...]
    voice_turns: int
    analysed_turns: int
    emotion_counts: Mapping[str, int]
    mean_valence: float | None
    mean_arousal: float | None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class SessionEmotionService:
    def __init__(self, mapping: EmotionMapping) -> None:
        self._mapping = mapping

    def timeline(
        self, turns: Iterable[SessionTurn], readings: Iterable[TurnEmotion]
    ) -> EmotionTimeline:
        """Keep input transcript order; readings must be in append order, oldest first.

        Each voice turn contributes at most once, using its latest reading.
        Dimensions are per-turn means over mapped, non-null values only.
        """
        grouped: dict[str, list[TurnEmotion]] = defaultdict(list)
        for reading in readings:
            grouped[reading.turn_id].append(reading)
        entries: list[TimelineEntry] = []
        products: list[ProductEmotion] = []
        for turn in turns:
            history = tuple(grouped[turn.turn_id]) if turn.modality == "voice" else ()
            product = self._mapping.project(history[-1]) if history else None
            entries.append(TimelineEntry(turn, history, product))
            if product is not None:
                products.append(product)
        return EmotionTimeline(
            tuple(entries),
            sum(e.turn.modality == "voice" for e in entries),
            len(products),
            dict(Counter(p.emotion for p in products)),
            _mean([p.valence for p in products if p.valence is not None]),
            _mean([p.arousal for p in products if p.arousal is not None]),
        )

    def recap(self, timeline: EmotionTimeline) -> str:
        if timeline.analysed_turns == 0:
            return "No usable voice-tone estimates for this session."
        counts = ", ".join(
            f"{name}: {count}"
            for name, count in sorted(timeline.emotion_counts.items())
        )
        return (
            f"Voice-tone estimates on {timeline.analysed_turns} of {timeline.voice_turns} voice turns: {counts}. "
            "These are uncertain voice-tone estimates, not facts about feelings."
        )


def reanalyse(
    turns: Iterable[SessionTurn],
    adapter: TurnEmotionAdapter,
    load_audio: Callable[[str], bytes | None],
    append: Callable[[TurnEmotion], object],
) -> dict[str, int]:
    """Append new records; never replace historical readings or inferred emotion.

    The caller supplies retained PCM16 mono 16 kHz audio and a fenced append
    that raises if it cannot persist. Storage errors propagate so a job can retry.
    """
    counts = {"stored": 0, "missing_audio": 0, "unavailable": 0}
    for turn in turns:
        if turn.modality != "voice":
            continue
        if not adapter.enabled:
            counts["unavailable"] += 1
            continue
        try:
            audio = load_audio(turn.turn_id)
        except FileNotFoundError:
            audio = None
        if audio is None:
            counts["missing_audio"] += 1
            continue
        reading = adapter.analyze(turn.turn_id, audio)
        if reading.record is None:
            counts["unavailable"] += 1
            continue
        append(reading)
        counts["stored"] += 1
    return counts
