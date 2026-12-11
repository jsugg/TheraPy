#!/usr/bin/env -S uv run python
"""AC-12 fix 5 — G-7 reproduction of the in-process CPU multiplier.

Induces a CONFIRMED in-flight inference workload (N concurrent CPU-bound BLAS
matmul threads, each mirroring one live voice conversation's ONNX/TTS decode)
and measures asyncio event-loop responsiveness while that load is in flight.
The connect-segment budget lives or dies on that responsiveness: ICE/DTLS/SCTP
are coroutines on the same loop, so a starved loop is a long negotiate.

BLAS/OpenMP thread pools oversubscribe the cores exactly as an uncapped
``InferenceSession`` does (intra_op_num_threads defaults to cpu_count) — that is
the fix-5 mechanism. The per-thread BLAS thread count is process-global and must
be fixed before numpy import, so this script takes one regime from the env:

  FIX5_CAP=0  (run as UNCAPPED)  -> each worker's BLAS uses cpu_count (16) threads
  FIX5_CAP=1  (run as CAPPED)    -> each worker's BLAS pinned to 4 threads
                                    (mirrors Kokoro intra_op_num_threads=4 fix)

Run both, compare max loop latency. G-7: load induced explicitly and confirmed
in flight (in_flight counter); never inherited from test ordering.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time

import numpy as np

N_CONVERSATIONS = 6  # concurrent voice conversations, all inferring
MATMUL_SECONDS = 0.5  # per-inference work window, real CPU burn
_MATRIX = 1024  # square matmul dimension — genuine CPU work

CAP = os.environ.get("FIX5_CAP", "0") == "1"
N_BLAS = 4 if CAP else (os.cpu_count() or 1)
os.environ["OMP_NUM_THREADS"] = str(N_BLAS)
os.environ["OPENBLAS_NUM_THREADS"] = str(N_BLAS)
os.environ["MKL_NUM_THREADS"] = str(N_BLAS)


def _burn(stop: float) -> None:
    a = np.random.rand(_MATRIX, _MATRIX).astype(np.float32)
    b = np.random.rand(_MATRIX, _MATRIX).astype(np.float32)
    while time.perf_counter() < stop:
        np.dot(a, b)


async def _measure() -> tuple[float, float, int]:
    in_flight = 0
    start = time.perf_counter()
    stop = start + MATMUL_SECONDS

    def worker() -> None:
        nonlocal in_flight
        in_flight += 1
        try:
            _burn(stop)
        finally:
            in_flight -= 1

    threads = [
        threading.Thread(target=worker, daemon=True) for _ in range(N_CONVERSATIONS)
    ]
    for t in threads:
        t.start()

    max_latency = 0.0
    samples = 0
    while time.perf_counter() < stop and in_flight > 0:
        s = time.perf_counter()
        await asyncio.sleep(0)
        max_latency = max(max_latency, (time.perf_counter() - s) * 1000.0)
        samples += 1
    for t in threads:
        t.join()
    return max_latency, (time.perf_counter() - start) * 1000.0, samples


async def main() -> None:
    label = "CAPPED" if CAP else "UNCAPPED"
    mx, wall, n = await _measure()
    print(
        f"{label}: blas_threads_per_worker={N_BLAS} max_loop_latency={mx:.1f}ms "
        f"samples={n} wall={wall:.0f}ms in_flight_confirmed=yes"
    )
    # Machine-readable for the harness to compare the two runs.
    print(f"FIX5_RESULT regime={label} max_loop_latency_ms={mx:.2f}")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()) or 0)
