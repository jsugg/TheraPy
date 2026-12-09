"""Each conversation decides where its own turns end.

One smart-turn analyzer used to serve every pipeline, ``clear()``ed on each
build, on the claim that one pipeline runs at a time. A departing pipeline runs
on for up to 240 s beside the next conversation's, so both streams' audio went
into one buffer: one conversation's silence counted toward the other's turn
end, and one's verdict wiped the other's utterance. Each pipeline now owns its
analyzer. Only the ONNX session is shared, built once at startup, so no
connection pays a session build (AC-14).

Container-only: the container is the supported runtime for the ``pipecat``
realtime stack.
"""

from __future__ import annotations

import asyncio
import threading
import wave
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import onnxruntime
import pytest
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.metrics.metrics import TurnMetricsData
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

from therapy.integrations.pipecat import pipeline

_RATE = 16_000
# The analyzer reads speech from the VAD flag, not the samples: 20 ms of zeros.
_FRAME = bytes(2 * _RATE // 50)
_AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio"
_CLIPS = ("como-estas.wav", "dia-largo.wav", "hola-alder.wav", "one_sentence_16k.wav")
_ROUNDS = 2

type _Verdict = tuple[EndOfTurnState, bool]


def _flags(*spans: tuple[bool, float]) -> list[bool]:
    """One VAD flag per 20 ms frame, from (is_speech, seconds) spans."""
    return [speech for speech, seconds in spans for _ in range(round(seconds * 50))]


# Past the analyzer's 3 s silence fallback once: this turn ends on its own.
_ENDS = _flags((True, 0.5), (False, 3.2))
# Thinking pauses, none of them 3 s: on its own this turn never ends.
_PAUSES = _flags((True, 0.5), (False, 2.0), (True, 0.5), (False, 0.7))


class _Runs(Protocol):
    def run(
        self, output_names: object, input_feed: Mapping[str, object], /
    ) -> Sequence[Any]: ...


class _InFlight:
    """The real session's ``run``, counting how many callers are inside it at once."""

    def __init__(self, session: _Runs) -> None:
        self._session = session
        self._lock = threading.Lock()
        self._inside = 0
        self.most = 0

    def run(
        self, output_names: object, input_feed: Mapping[str, object], /
    ) -> Sequence[Any]:
        with self._lock:
            self._inside += 1
            self.most = max(self.most, self._inside)
        try:
            return self._session.run(output_names, input_feed)
        finally:
            with self._lock:
                self._inside -= 1


@pytest.fixture
def warm() -> None:
    pipeline.prewarm_turn_detection()
    assert pipeline.turn_detection_is_warm()


def _analyzer_of_a_new_pipeline() -> BaseTurnAnalyzer:
    """The smart-turn analyzer one pipeline build hands pipecat."""
    strategies = pipeline.user_aggregator_params().user_turn_strategies
    stop = (strategies.stop or []) if strategies else []
    for strategy in stop:
        if isinstance(strategy, TurnAnalyzerUserTurnStopStrategy):
            # pipecat 1.5 has no accessor for the analyzer the strategy holds,
            # and that object, not our builder, is what this is about.
            analyzer = vars(strategy)["_turn_analyzer"]
            assert isinstance(analyzer, BaseTurnAnalyzer)
            analyzer.set_sample_rate(_RATE)
            return analyzer
    raise AssertionError("no smart-turn strategy installed in the aggregator")


def _hear(analyzer: BaseTurnAnalyzer, speech: bool) -> _Verdict:
    return analyzer.append_audio(_FRAME, speech), analyzer.speech_triggered


def _alone(flags: Sequence[bool]) -> list[_Verdict]:
    analyzer = _analyzer_of_a_new_pipeline()
    return [_hear(analyzer, speech) for speech in flags]


def test_two_conversations_reach_the_verdicts_each_reaches_alone(warm: None) -> None:
    ends_alone = _alone(_ENDS)
    pauses_alone = _alone(_PAUSES)
    assert [state for state, _ in ends_alone].count(EndOfTurnState.COMPLETE) == 1
    assert all(state is EndOfTurnState.INCOMPLETE for state, _ in pauses_alone)

    departing = _analyzer_of_a_new_pipeline()
    live = _analyzer_of_a_new_pipeline()
    ends_together: list[_Verdict] = []
    pauses_together: list[_Verdict] = []
    for ends_speech, pauses_speech in zip(_ENDS, _PAUSES, strict=True):
        ends_together.append(_hear(departing, ends_speech))
        pauses_together.append(_hear(live, pauses_speech))

    assert pauses_together == pauses_alone, (
        "the departing conversation's silence ended the live one's turn mid-sentence"
    )
    assert ends_together == ends_alone, (
        "the live conversation's speech kept the departing one's turn open"
    )


def test_a_pipeline_build_builds_no_smart_turn_session_once_warm(
    warm: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[object] = []
    original = cast("Callable[..., None]", onnxruntime.InferenceSession.__init__)

    def counting_init(
        self: onnxruntime.InferenceSession, *args: object, **kwargs: object
    ) -> None:
        built.append(args)
        original(self, *args, **kwargs)

    monkeypatch.setattr(onnxruntime.InferenceSession, "__init__", counting_init)

    first = _analyzer_of_a_new_pipeline()
    second = _analyzer_of_a_new_pipeline()

    assert built == [], "a pipeline build built its own smart-turn ONNX session"
    assert first is not second, "two pipelines share one smart-turn analyzer"
    assert vars(first)["_session"] is vars(second)["_session"]


def _clip(name: str) -> bytes:
    with wave.open(str(_AUDIO / name), "rb") as clip:
        assert clip.getframerate() == _RATE
        return clip.readframes(clip.getnframes())


async def _score(analyzer: BaseTurnAnalyzer, audio: bytes) -> float:
    analyzer.clear()
    analyzer.append_audio(audio, True)
    _, metrics = await analyzer.analyze_end_of_turn()
    assert isinstance(metrics, TurnMetricsData)
    return metrics.probability


def test_two_pipelines_score_on_the_one_session_at_once_as_they_do_alone(
    warm: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U3: ONNX Runtime's ``Run`` is thread-safe; this holds it to that.

    Each analyzer scores on its own executor thread, so two pipelines call
    ``run`` on the one session concurrently. Every concurrent score must equal,
    bit for bit, the score of the same clip scored alone.
    """
    clips = [_clip(name) for name in _CLIPS]
    first = _analyzer_of_a_new_pipeline()
    second = _analyzer_of_a_new_pipeline()
    assert first is not second, "U3 needs two pipelines' analyzers"
    session: _Runs = vars(first)["_session"]
    assert vars(second)["_session"] is session
    in_flight = _InFlight(session)
    monkeypatch.setitem(vars(first), "_session", in_flight)
    monkeypatch.setitem(vars(second), "_session", in_flight)

    async def scenario() -> tuple[list[float], list[tuple[float, float]]]:
        alone = [await _score(first, clip) for clip in clips]
        together: list[tuple[float, float]] = []
        for _ in range(_ROUNDS):
            for index, clip in enumerate(clips):
                mine, theirs = await asyncio.gather(
                    _score(first, clip), _score(second, clips[-1 - index])
                )
                together.append((mine, theirs))
        return alone, together

    alone, together = asyncio.run(scenario())

    assert len(set(alone)) == len(alone), "two clips score alike; cross-talk could hide"
    expected = [(alone[i], alone[-1 - i]) for i in range(len(clips))] * _ROUNDS
    assert together == expected, "a score changed while another pipeline scored"
    assert in_flight.most == 2, "the two pipelines never scored at once"
