"""The embedding prewarm must not take the event loop away from the server.

RED 2 / RED 3: `memory.prewarm` held the loop for 22.741 s with
`on_cpu=289.819, runq_wait=415.555` across a 25.503 s window -- neither computing
nor starved of a core, so asleep on a lock. A `ThreadPoolExecutor` moves work off
the loop's task queue, not off its interpreter, and the GIL is process-wide:
ONNX Runtime's `initialize_session` and tokenizers' `from_file` both load without
releasing it.
"""

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from therapy.knowledge import embeddings

#: The server heartbeats far faster than this; half a second is already a
#: connect-visible outage, and the observed hold was 45x it.
MAX_LOOP_GAP_S = 0.5
HEARTBEAT_S = 0.025


async def _worst_loop_gap_during_prewarm() -> float:
    """Largest interval the loop went unserved while the prewarm ran.

    The prewarm is dispatched exactly as `server/app.py` dispatches it, so this
    measures the production path rather than a reconstruction of it.
    """
    gaps: list[float] = []

    async def heartbeat() -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    beat = asyncio.create_task(heartbeat())
    try:
        await asyncio.to_thread(embeddings.prewarm_embeddings)
    finally:
        beat.cancel()
        await asyncio.gather(beat, return_exceptions=True)
    return max(gaps) if gaps else 0.0


@pytest.fixture
def own_embedding_workers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The prewarm spawns a real child; it must not outlive this test."""
    workers: dict[Path, embeddings._EmbeddingWorker] = {}  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(embeddings, "_workers", workers)
    yield
    for worker in workers.values():
        worker.close()


@pytest.mark.integration
@pytest.mark.usefixtures("own_embedding_workers")
def test_prewarming_the_embedding_model_does_not_freeze_the_event_loop() -> None:
    """Observation window, stated before the run.

    A heartbeat coroutine is scheduled every 25 ms for the whole duration of a
    real prewarm on the production dispatch path. Every gap between consecutive
    beats is recorded and the largest is asserted under 500 ms. A pass means the
    loop stayed servable throughout; a red names the outage in seconds. The
    bound is deliberately 20x the heartbeat: this is not a latency budget, it is
    the difference between a server that answers and one that is gone.
    """
    worst = asyncio.run(_worst_loop_gap_during_prewarm())
    assert worst < MAX_LOOP_GAP_S, (
        f"the loop went unserved for {worst:.3f}s during the embedding prewarm; "
        f"budget is {MAX_LOOP_GAP_S}s"
    )
