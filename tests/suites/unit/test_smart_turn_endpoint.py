"""Smart Turn v3.2 asked about one hands-free pause, by the model the server already runs."""

from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np
import pytest

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    SMART_TURN_COMMIT_THRESHOLD,
    SMART_TURN_MAX_BYTES,
    predict_turn_completion,
)

pytestmark = pytest.mark.unit

AUDIO = Path(__file__).parents[2] / "data/audio"
RATE = 16_000


def _clip(name: str) -> np.ndarray:
    with wave.open(str(AUDIO / name)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")


def _spoken(pcm: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(pcm) > 0.01 * 32768)
    return pcm[: loud[-1] + 1]


def _paused(pcm: np.ndarray, seconds: float = 1.2) -> bytes:
    """Speech and the quiet a hands-free pause has heard when it asks."""
    return np.concatenate([pcm, np.zeros(int(seconds * RATE), dtype="<i2")]).tobytes()


#: "Hoy tuve un día muy largo y me gustaría hablar de ello contigo." whole.
COMPLETE = _paused(_spoken(_clip("dia-largo.wav")))
#: An English sentence stopped 60 % of the way through its speech.
INCOMPLETE = _paused(_spoken(_clip("one_sentence_16k.wav"))[: int(0.6 * len(_spoken(_clip("one_sentence_16k.wav"))))])


def test_a_finished_sentence_commits_and_one_cut_mid_thought_extends() -> None:
    complete, p_complete = predict_turn_completion(COMPLETE)
    incomplete, p_incomplete = predict_turn_completion(INCOMPLETE)
    print("SMART_TURN_PROBABILITY", {"complete": p_complete, "incomplete": p_incomplete})
    assert 0.0 <= p_incomplete < SMART_TURN_COMMIT_THRESHOLD <= p_complete <= 1.0
    assert (complete, incomplete) == (True, False)


def test_the_verdict_is_the_server_analyzers_own_for_the_same_audio() -> None:
    analyzer = pipeline._SmartTurnOverSharedSession(pipeline._warm_smart_turn_session())  # pyright: ignore[reportPrivateUsage]
    for pcm in (COMPLETE, INCOMPLETE):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        expected = float(analyzer._predict_endpoint(audio)["probability"])  # pyright: ignore[reportPrivateUsage]
        assert abs(predict_turn_completion(pcm)[1] - expected) < 1e-6


def test_a_check_takes_well_under_the_pages_budget() -> None:
    predict_turn_completion(COMPLETE)
    timings: list[float] = []
    for _ in range(10):
        started = time.perf_counter()
        predict_turn_completion(COMPLETE)
        timings.append((time.perf_counter() - started) * 1000)
    median = sorted(timings)[len(timings) // 2]
    print("SMART_TURN_LATENCY_MS", {"median": median, "max": max(timings)})
    assert median < 200


def test_the_session_scores_on_two_threads() -> None:
    session = pipeline._warm_smart_turn_session()  # pyright: ignore[reportPrivateUsage]
    assert session.get_session_options().intra_op_num_threads == 2


def test_exactly_the_threshold_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    class Scored:
        def __init__(self, probability: float) -> None:
            self.probability = probability

        def run(self, _outputs: object, _feeds: object) -> list[np.ndarray]:
            return [np.array([[self.probability]], dtype=np.float32)]

    assert SMART_TURN_COMMIT_THRESHOLD == 0.5
    for probability, complete in ((0.5, True), (0.4999, False)):
        monkeypatch.setattr(pipeline, "_warm_smart_turn_session", lambda p=probability: Scored(p))
        verdict, scored = predict_turn_completion(b"\0\0")
        assert verdict is complete
        assert abs(scored - probability) < 1e-6


def test_eight_seconds_is_the_most_it_hears() -> None:
    assert SMART_TURN_MAX_BYTES == 8 * RATE * 2
    assert predict_turn_completion(bytes(SMART_TURN_MAX_BYTES))[1] >= 0.0
    for pcm, reason in ((b"", "16-bit"), (b"\0", "16-bit"), (bytes(SMART_TURN_MAX_BYTES + 2), "8 s")):
        with pytest.raises(ValueError, match=reason):
            predict_turn_completion(pcm)


def test_extra_patient_extends_an_ambiguous_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    class Scored:
        def run(self, _outputs: object, _feeds: object) -> list[np.ndarray]:
            return [np.array([[0.6]], dtype=np.float32)]

    monkeypatch.setattr(pipeline, "_warm_smart_turn_session", Scored)
    assert predict_turn_completion(b"\0\0", timing="normal")[0] is True
    assert predict_turn_completion(b"\0\0", timing="extra_patient")[0] is False
