"""Whisper's OpenMP threads sleep while they wait instead of spinning.

CTranslate2 ships its own libgomp, whose default is to spin a waiting thread
before it sleeps. On the OrbStack 2.2.5 VM the server runs in, that spin made a
4-thread decode of a 3.4 s sentence take 65.4 s where 1 thread took 4.0 s, and
`OMP_WAIT_POLICY=PASSIVE` brought 4 threads back to 4.2 s (real-e2e: every
`voice.recording_heard_out` went 3.4-7.7 s -> 78-90 s after the upgrade, and the
stall carrier failed `no exact LLM attempt started`). libgomp reads the policy
once, when it is loaded, so it belongs in the environment every process in the
container starts with — the watchdog's server, the e2e servers (`docker compose
exec` inherits it), spawned workers and one-off tools alike.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import yaml


def test_every_process_in_the_container_starts_with_sleeping_openmp_waits() -> None:
    """Observation window: the `therapy` service's declared environment."""
    compose = Path(__file__).resolve().parents[3] / "compose.yaml"
    services = cast(
        "dict[str, dict[str, object]]", yaml.safe_load(compose.read_text())["services"]
    )
    environment = cast("dict[str, object]", services["therapy"].get("environment", {}))
    assert environment.get("OMP_WAIT_POLICY") == "PASSIVE", (
        "the therapy container starts its processes with libgomp's spin-wait default"
    )
