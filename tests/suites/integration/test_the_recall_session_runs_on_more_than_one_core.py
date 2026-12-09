"""The recall model's ONNX session gets the cores its threads ask for.

Measured in the container (VERIFICATION "AC-4 RCA"): an ONNX session built after
CTranslate2 has loaded Whisper in the same process runs its intra-op threads on
one core (Kokoro 14.9 s on 1.0 core instead of 4.0 s on 3.7). Recall is an ONNX
session in that process too (C2 S1), so the service builds it before Whisper.

This runs the service's own `_load` in a fresh process with real Whisper and
real recall weights (the synthesizer is a stand-in: cheap, and not what is
measured), then times one fixed 128-passage batch in the same loop's executor.
CPU seconds over wall seconds is the cores the session used.

Mutation: build the recall model after Whisper in `InferenceService._load` ->
the batch runs on one core (cores ≈ 1.0) -> RED.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_REPO = Path(__file__).resolve().parents[3]
_PROBE = "tests.suites.integration.inference_recall_threads_probe"
_STAND_IN_SYNTHESIZER = (
    "tests.suites.integration.inference_decoder_fixture:create_synthesizer"
)
#: One core reads ≈1.0; a pool spread over two or more reads well above this.
_MIN_CORES = 1.5
#: Whisper and the recall weights load from the container's caches.
_PROBE_TIMEOUT_S = 300


def test_the_recall_session_runs_on_more_than_one_core() -> None:
    environment = {
        name: value
        for name, value in os.environ.items()
        if name
        not in (
            "THERAPY_INFERENCE_DECODER_FACTORY",
            "THERAPY_INFERENCE_EMBEDDER_FACTORY",
        )
    }
    environment["THERAPY_ENVIRONMENT"] = "test"
    environment["THERAPY_INFERENCE_SYNTHESIZER_FACTORY"] = _STAND_IN_SYNTHESIZER

    completed = subprocess.run(
        [sys.executable, "-m", _PROBE],
        env=environment,
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT_S,
        check=False,
    )
    lines = [
        line.removeprefix("RECALL_THREADS ")
        for line in completed.stdout.splitlines()
        if line.startswith("RECALL_THREADS ")
    ]
    failure = f"exit {completed.returncode}: {completed.stderr[-4000:]}"
    assert completed.returncode == 0, f"the probe failed, {failure}"
    assert lines, f"the probe measured nothing, {failure}"
    measured = cast("dict[str, object]", json.loads(lines[-1]))
    print(f"RECALL_THREADS {json.dumps(measured, sort_keys=True)}", flush=True)

    assert measured["states"] == {"tts": "ready", "recall": "ready", "stt": "ready"}
    usable = min(
        cast(int, measured["intra_op_threads"]), cast(int, measured["usable_cores"])
    )
    if usable < 2:
        pytest.skip(f"one usable core, so one core proves nothing: {measured}")
    cores = cast(float, measured["cores"])
    assert cores > _MIN_CORES, (
        f"the recall session used {cores:.2f} cores for {usable} threads: built "
        f"after Whisper, its pool runs on one core: {measured}"
    )
