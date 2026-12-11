"""How many conversation workers the server keeps warm, and how it watches them."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from therapy.observability.loop_heartbeat import MAX_WORKER_LOOPS
from therapy.supervision import LivenessSettings

VOICE_WORKERS_ENV: Final = "THERAPY_VOICE_WORKERS"
DEFAULT_VOICE_WORKERS: Final = 2
WARM_TIMEOUT_ENV: Final = "THERAPY_WORKER_WARM_TIMEOUT_S"
#: Above the 180 s a worker's own warm-up may wait for the inference service
#: (`THERAPY_INFERENCE_WARM_TIMEOUT_S`), plus its local warm-up on a busy host.
DEFAULT_WARM_TIMEOUT_S: Final = 240.0


def voice_worker_count(environ: Mapping[str, str] | None = None) -> int:
    """`THERAPY_VOICE_WORKERS`, defaulted to 2; raises `ValueError` when invalid.

    Read by every process that has to agree on it — the server that starts the
    workers, each worker checking its own index, and the supervisor that
    watches one loop per worker — from the environment they all inherit.
    """
    source = os.environ if environ is None else environ
    raw = source.get(VOICE_WORKERS_ENV)
    if raw is None:
        return DEFAULT_VOICE_WORKERS
    try:
        count = int(raw)
    except ValueError as exc:
        raise ValueError(f"{VOICE_WORKERS_ENV} must be an integer") from exc
    if not 1 <= count <= MAX_WORKER_LOOPS:
        raise ValueError(
            f"{VOICE_WORKERS_ENV} must be between 1 and {MAX_WORKER_LOOPS}"
        )
    return count


def worker_liveness(environ: Mapping[str, str] | None = None) -> LivenessSettings:
    """`THERAPY_WORKER_HELLO_*`, as the pool watches each worker; raises `ValueError`.

    Main's attach reads it too, so its bound follows the pool's clock (R24, R26).
    """
    return LivenessSettings.from_env(environ, prefix="THERAPY_WORKER")


@dataclass(frozen=True, slots=True)
class WorkerPoolSettings:
    """Everything the server's worker pool is configured with, checked at once."""

    worker_count: int
    liveness: LivenessSettings
    warm_timeout_s: float

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> WorkerPoolSettings:
        """Read and check every worker setting; raises `ValueError` on any invalid.

        `THERAPY_VOICE_WORKERS`, `THERAPY_WORKER_HELLO_*` (as the inference
        service's `THERAPY_INFERENCE_HELLO_*`) and `THERAPY_WORKER_WARM_TIMEOUT_S`.
        """
        source = os.environ if environ is None else environ
        raw_timeout = source.get(WARM_TIMEOUT_ENV)
        try:
            warm_timeout_s = (
                DEFAULT_WARM_TIMEOUT_S if raw_timeout is None else float(raw_timeout)
            )
        except ValueError as exc:
            raise ValueError(f"{WARM_TIMEOUT_ENV} must be a float") from exc
        if not warm_timeout_s > 0:
            raise ValueError(f"{WARM_TIMEOUT_ENV} must be greater than 0")
        return cls(
            worker_count=voice_worker_count(source),
            liveness=worker_liveness(source),
            warm_timeout_s=warm_timeout_s,
        )
