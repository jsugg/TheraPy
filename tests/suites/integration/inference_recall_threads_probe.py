"""Run the inference service's own model loads, then time one recall batch.

A fresh process on purpose: the thread state CTranslate2 and ONNX Runtime leave
behind is per process, and the order this process loads in is what is measured.
The loads and the batch share one event loop and its executor, as in the
service. Prints one `RECALL_THREADS {json}` line.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

from therapy.inference import service as inference_service

#: Fixed, and large enough for one native call to spread over the pool.
BATCH: tuple[str, ...] = tuple(
    f"passage {index}: I slept badly again and the meeting ran long"
    for index in range(128)
)
#: The intra-op threads `FastEmbedBackend` asks ONNX Runtime for.
INTRA_OP_THREADS = max(1, min(os.cpu_count() or 1, 4))


def _usable_cores() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


async def _measure() -> dict[str, object]:
    service = inference_service.InferenceService(
        Path(tempfile.mkdtemp()) / "probe.sock"
    )
    await service._load()  # pyright: ignore[reportPrivateUsage]
    states = dict(service._model_states)  # pyright: ignore[reportPrivateUsage]
    embedder = service._embedder  # pyright: ignore[reportPrivateUsage]
    measured: dict[str, object] = {
        "states": states,
        "intra_op_threads": INTRA_OP_THREADS,
        "usable_cores": _usable_cores(),
    }
    if embedder is None:
        return measured
    # First-run allocations are not what is measured.
    await asyncio.to_thread(embedder.embed_documents, list(BATCH[:8]))
    cpu_started = time.process_time()
    wall_started = time.perf_counter()
    await asyncio.to_thread(embedder.embed_documents, list(BATCH))
    cpu_s = time.process_time() - cpu_started
    wall_s = time.perf_counter() - wall_started
    measured |= {"cpu_s": cpu_s, "wall_s": wall_s, "cores": cpu_s / wall_s}
    return measured


def main() -> int:
    measured = asyncio.run(_measure())
    print(f"RECALL_THREADS {json.dumps(measured, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
