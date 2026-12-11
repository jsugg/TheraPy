"""The part of `ser.api` the analyser child uses, driven by FAKE_SER_PLAN.

FAKE_SER_PLAN names a file holding a JSON list of steps, one taken per
`analyze` call by whichever child is running, then "ok": a SER status,
"sleep:<seconds>", "die", "usage", or "spawn" (start another nested worker,
as SER does when it replaces its own, then "ok"). FAKE_SER_LOAD="fail" makes
loading fail; "sleep:<seconds>" makes it that slow. FAKE_SER_LOADS, a path,
receives one JSON line as each load begins and another as it ends. FAKE_SER_SEEN, a path, receives one JSON line per call
describing the samples the analyser was given. FAKE_SER_WORKER, a path, makes
loading start a nested worker process, as SER's own worker isolation does, and
appends its pid there.
"""

import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

UTTERANCE_SCHEMA_VERSION = "ser.utterance/v2"
_LABELS = (
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
)


class AnalysisError(Exception):
    pass


class AnalysisModelUnavailableError(Exception):
    pass


class AnalysisUsageError(AnalysisError):
    pass


class AnalysisModelLoadError(AnalysisError):
    pass


@dataclass(frozen=True)
class AnalysisConfig:
    min_duration_s: float = 0.3
    max_duration_s: float = 120.0
    timeout_floor_s: float = 10.0
    timeout_per_audio_second: float = 2.0
    isolation: str = "worker"
    max_threads: int = 2
    worker_nice: int = 19
    worker_start_timeout_s: float = 60.0


def _next_step() -> str:
    path = os.environ.get("FAKE_SER_PLAN")
    if not path:
        return "ok"
    with open(path, encoding="utf-8") as handle:
        plan = json.load(handle)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(plan[1:], handle)
    return plan[0] if plan else "ok"


def _log_load(phase: str, config: AnalysisConfig | None) -> None:
    path = os.environ.get("FAKE_SER_LOADS")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "phase": phase,
                    "pid": os.getpid(),
                    "at": time.monotonic(),
                    "nice": os.getpriority(os.PRIO_PROCESS, 0),
                    "worker_nice": config.worker_nice if config else None,
                }
            )
            + "\n"
        )


def _start_worker() -> None:
    worker_pids = os.environ.get("FAKE_SER_WORKER")
    if not worker_pids:
        return
    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    with open(worker_pids, "a", encoding="utf-8") as handle:
        handle.write(f"{worker.pid}\n")


class UtteranceAnalyzer:
    def __init__(self, config: AnalysisConfig) -> None:
        self._config = config

    @classmethod
    def load(
        cls,
        *,
        profile: str,
        model_path: str | None = None,
        expected_sha256: str | None = None,
        config: AnalysisConfig | None = None,
        **_: object,
    ) -> "UtteranceAnalyzer":
        load = os.environ.get("FAKE_SER_LOAD", "")
        _log_load("start", config)
        if load == "fail":
            raise AnalysisModelLoadError("no model")
        if config is None or config.isolation != "worker":
            raise AnalysisUsageError("the live path runs in SER's worker")
        _start_worker()
        if load.startswith("sleep:"):
            time.sleep(float(load.removeprefix("sleep:")))
        _log_load("end", config)
        return cls(config)

    def analyze(
        self,
        audio: npt.ArrayLike,
        *,
        sample_rate_hz: int | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        step = _next_step()
        samples: npt.NDArray[np.float32] = np.asarray(audio, dtype=np.float32)
        lock_held = False
        with open(os.path.join(os.environ["NUMBA_CACHE_DIR"], ".start.lock"), "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_held = True
        seen = os.environ.get("FAKE_SER_SEEN")
        if seen:
            with open(seen, "a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "dtype": str(samples.dtype),
                            "count": int(samples.size),
                            "min": float(samples.min()) if samples.size else 0.0,
                            "max": float(samples.max()) if samples.size else 0.0,
                            "sample_rate_hz": sample_rate_hz,
                            "language": language,
                            "cache_lock_held": lock_held,
                            "nice": os.getpriority(os.PRIO_PROCESS, 0),
                            "min_duration_s": self._config.min_duration_s,
                            "max_duration_s": self._config.max_duration_s,
                            "isolation": self._config.isolation,
                            "max_threads": self._config.max_threads,
                            "worker_nice": self._config.worker_nice,
                            "worker_start_timeout_s": self._config.worker_start_timeout_s,
                            "numba_cache_dir": os.environ.get("NUMBA_CACHE_DIR"),
                        }
                    )
                    + "\n"
                )
        if step == "die":
            os._exit(9)
        if step == "usage":
            raise AnalysisUsageError("bad call")
        if step == "spawn":
            _start_worker()
            step = "ok"
        if step.startswith("sleep:"):
            time.sleep(float(step.removeprefix("sleep:")))
            step = "ok"
        ok = step == "ok"
        labels = {label: (0.95 if label == "calm" else 0.05 / 7) for label in _LABELS}
        duration = samples.size / (sample_rate_hz or 16000)
        record: dict[str, object] = {
            "schema_version": UTTERANCE_SCHEMA_VERSION,
            "ser_version": "1.2.0",
            "model_id": "fake-fast-1",
            "model_sha256": "cd" * 32,
            "label_set_id": "labels:c6e1e67f97b725a52c927353a3b7fbd079e9219b6efc92cc495c98c416f3b718",
            "labels": labels if ok else None,
            "top_label": "calm" if ok else None,
            "confidence": 0.95 if ok else None,
            "frames": [{"start_s": 0.0, "end_s": duration, "labels": labels}] if ok else None,
            "dimensions": None,
            "confidence_floor": 0.5,
            "proven_language_set_id": "en-v1",
            "audio": {
                "duration_s": duration,
                "input_sample_rate_hz": sample_rate_hz,
            },
            "status": step,
            "timing_ms": {"features": 1, "predict": 1},
        }

        if step in ("low_confidence", "language_unproven"):
            record["unaccepted_model_output"] = {
                "scores": labels, "confidence": 0.95, "language": language,
            }
        return record

    def close(self) -> None:
        pass
