"""Two real ORT graphs exercise the serving observer and inherited thread policy."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort


@dataclass
class StreamConfig:
    isolation: str
    max_concurrent_streams: int
    max_threads: int
    min_duration_s: float
    max_duration_s: float


class _Session:
    def __init__(self, analyzer: StreamingAnalyzer, language: str | None) -> None:
        self.analyzer = analyzer
        self.language = language
        self._has_signal = False

    def push_pcm(self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> None:
        del sample_rate_hz
        if samples.size and float(np.max(np.abs(samples))) > 0.0:
            self._has_signal = True
        self.analyzer.pushes += 1
        block = os.environ.get("FAKE_SER_BLOCK")
        if self.analyzer.pushes > 1 and block and Path(block).exists():
            Path(block + ".entered").touch()
            while Path(block).exists():
                time.sleep(0.01)
        inputs = np.zeros((3, 2), dtype=np.float32)
        for graph in self.analyzer.graphs:
            graph.run(None, {"X": inputs})

    def finalize(self, *, reset: bool, language: str | None = None) -> dict[str, Any]:
        del reset, language
        status = "ok" if self._has_signal else "silent"
        return {"record": {"status": status, "schema_version": "ser.utterance/v3"}}

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


class StreamingAnalyzer:
    def __init__(self, config: StreamConfig) -> None:
        if config.isolation != "inline":
            raise ValueError("expected inline streaming")
        worker_file = os.environ.get("FAKE_SER_WORKER")
        if worker_file:
            worker = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(300)"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with Path(worker_file).open("a") as handle:
                handle.write(f"{worker.pid}\n")
        model = str(Path(ort.__file__).parent / "datasets" / "mul_1.onnx")
        sess = ort.SessionOptions()
        sess.intra_op_num_threads = sess.inter_op_num_threads = config.max_threads
        self.pushes = 0
        self.graphs = [
            ort.InferenceSession(model, sess_options=sess, providers=["CPUExecutionProvider"]) for _ in range(2)
        ]

    @classmethod
    def load(cls, *, config: StreamConfig, **kwargs: object) -> StreamingAnalyzer:
        return cls(config)

    def open_stream(self, *, language: str | None) -> _Session:
        return _Session(self, language)

    def close(self) -> None:
        self.graphs.clear()
        receipt = os.environ.get("FAKE_SER_CLOSED")
        if receipt:
            Path(receipt).touch()
