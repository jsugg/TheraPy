"""An in-process stand-in for SER's analyser: any status on demand, slow, or dead."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from therapy.perception.ser_adapter import AnalyserUnavailable

LABELS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
MODEL_SHA256 = "ab" * 32
#: SER's id for these labels: "labels:" + sha256 of their sorted JSON.
LABEL_SET_ID = "labels:c6e1e67f97b725a52c927353a3b7fbd079e9219b6efc92cc495c98c416f3b718"


def ser_record(
    status: str = "ok",
    *,
    top_label: str = "sad",
    confidence: float = 0.95,
    duration_s: float = 1.0,
    model_id: str = "fake-fast-1",
    model_sha256: str = MODEL_SHA256,
) -> dict[str, object]:
    """A `ser.utterance/v2` record as SER writes it."""
    ok = status == "ok"
    rest = (1.0 - confidence) / (len(LABELS) - 1)
    labels = {label: (confidence if label == top_label else rest) for label in LABELS}
    record: dict[str, object] = {
        "schema_version": "ser.utterance/v2",
        "ser_version": "1.2.0",
        "model_id": model_id,
        "model_sha256": model_sha256,
        "label_set_id": LABEL_SET_ID,
        "labels": labels if ok else None,
        "top_label": top_label if ok else None,
        "confidence": confidence if ok else None,
        "frames": [{"start_s": 0.0, "end_s": duration_s, "labels": labels}]
        if ok
        else None,
        "dimensions": None,
        "confidence_floor": 0.5,
        "proven_language_set_id": "en-v1",
        "audio": {"duration_s": duration_s, "input_sample_rate_hz": 16000},
        "status": status,
        "timing_ms": {"features": 1, "predict": 2},
    }
    if status in ("low_confidence", "language_unproven"):
        record["unaccepted_model_output"] = {
            "confidence": confidence,
            "scores": labels,
            "language": "es" if status == "language_unproven" else "en",
        }
    return record


class FakeAnalyser:
    """Each call takes the next step of its plan, then `default`.

    A step is a SER status, `"slow:<status>"` (held until `release()`),
    `"die"` (unavailable from then on), or `"raise"` (one unexpected error).
    """

    def __init__(self, plan: Iterable[str] = (), *, default: str = "ok") -> None:
        self._plan = deque(plan)
        self._default = default
        self._gate = threading.Event()
        self._lock = threading.Lock()
        self.dead = False
        self.closed = False
        self.max_threads = 2
        self.calls: list[tuple[bytes, int]] = []
        self.languages: list[str | None] = []
        self.entered = threading.Event()

    def release(self) -> None:
        self._gate.set()

    def analyze(self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None) -> dict[str, object]:
        with self._lock:
            self.calls.append((pcm16, sample_rate_hz))
            self.languages.append(language)
            step = self._plan.popleft() if self._plan else self._default
        self.entered.set()
        if self.dead:
            raise AnalyserUnavailable("dead")
        if step == "die":
            self.dead = True
            raise AnalyserUnavailable("dead")
        if step == "raise":
            raise RuntimeError("unexpected")
        if step.startswith("slow:"):
            self._gate.wait(30)
            step = step.removeprefix("slow:")
        return ser_record(step, duration_s=len(pcm16) / 2 / sample_rate_hz)

    def close(self) -> None:
        self.closed = True
        self._gate.set()


class StreamingSession:
    def __init__(self, model: StreamingModel, language: str | None) -> None:
        self.model = model
        self.language = language
        self.heard: list[float] = []
        self.closed = False

    def push_pcm(self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> None:
        assert sample_rate_hz == 16_000
        self.model.entered.set()
        assert self.model.release.wait(5)
        self.heard.extend(samples.tolist())

    def finalize(self, *, reset: bool, language: str | None) -> dict[str, Any]:
        assert reset is False
        self.language = language
        return {"record": ser_record(), "kind": "final"}

    def cancel(self) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True


class StreamingModel:
    def __init__(self) -> None:
        self.sessions: list[StreamingSession] = []
        self.release = threading.Event()
        self.entered = threading.Event()
        self.offline_calls = 0

    def analyze(
        self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int, language: str | None
    ) -> dict[str, object]:
        self.offline_calls += 1
        return ser_record()

    def open_stream(self, *, language: str | None) -> StreamingSession:
        session = StreamingSession(self, language)
        self.sessions.append(session)
        return session
