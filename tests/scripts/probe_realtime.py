"""Does CLOCK_REALTIME go backward across a thread hop, the way CLOCK_MONOTONIC does?

Two arms, same shape, same hop. The monotonic arm is the CONTROL: this guest is
already known to read it backward about 4.2% of the time when the reading pair
straddles `asyncio.to_thread`. If the control does not reproduce that here, the
probe is not exercising the condition and its verdict on the realtime arm means
nothing -- a clean treatment arm next to a clean control is an untested probe,
not a refutation.

The realtime arm is the TREATMENT, and it is the one the export-worker red turns
on: `journal.py:600` decides whether a record is due by comparing wall-clock
timestamp strings, which is a different clock from the one this campaign has
characterised, and no result about the monotonic clock transfers to it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable


async def arm(read: Callable[[], float], rounds: int) -> tuple[int, float]:
    """Count readings that came back behind the one taken before the hop."""
    backward = 0
    worst = 0.0
    for _ in range(rounds):
        before = read()
        after = await asyncio.to_thread(read)
        delta = after - before
        if delta < 0.0:
            backward += 1
            worst = min(worst, delta)
    return backward, worst


async def main() -> None:
    rounds = 20_000
    for name, read in (
        ("monotonic (CONTROL)", time.monotonic),
        ("time (TREATMENT)", time.time),
    ):
        backward, worst = await arm(read, rounds)
        print(
            f"{name}: {backward}/{rounds} backward "
            f"({100.0 * backward / rounds:.2f}%), worst {worst * 1000.0:.3f} ms"
        )


if __name__ == "__main__":
    asyncio.run(main())
