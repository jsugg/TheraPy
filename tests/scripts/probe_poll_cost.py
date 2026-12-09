"""What does one poll of `_stored_user_turn_count()` actually cost?

The test that reds at `test_voice_turn_pipeline.py:1588` waits for the store to
reach two user turns by calling that helper every 0.02 s for 4 s. The helper
builds a **new** `MemoryStore` each call, and `MemoryStore.__init__` runs
`_init_schema()` — a full DDL script plus four pragmas — before it reads
anything. So the wait is not a cheap read of a counter; it is schema work on the
same database file the persist it is waiting for has to write to.

Two numbers decide whether that matters:

- the per-poll cost, which sets how much of the 4 s budget the waiter spends
  inside SQLite rather than sleeping;
- the same cost with the schema work removed (`_init_schema` skipped by reusing
  one store), which is the counterfactual — if the two are close, the schema
  work is not the story and this probe refutes its own hypothesis.

A third arm times `add_turn` while the poll loop runs, because the claim is
about contention and contention needs a writer to be measured at all.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

from therapy.memory.store import MemoryStore


def _user_turn_count_fresh_store() -> int:
    """Exactly what the test helper does: a new store per reading."""
    store = MemoryStore()
    return sum(
        1
        for session in store.sessions()
        for turn in store.session_turns(str(session["id"]))
        if turn["role"] == "user"
    )


def _user_turn_count_shared(store: MemoryStore) -> int:
    """The same reading with the schema work paid once instead of per poll."""
    return sum(
        1
        for session in store.sessions()
        for turn in store.session_turns(str(session["id"]))
        if turn["role"] == "user"
    )


def _time(label: str, call: object, rounds: int) -> float:
    """Aggregate, not per-call.

    `perf_counter` on this guest quantises to ~10 ms — a first pass of this
    probe reported a 0.00 ms median next to a 36.94 ms max, which is the clock
    speaking rather than the code. Timing the whole batch and dividing puts the
    quantum below the signal instead of on top of it.
    """
    started = time.perf_counter()
    for _ in range(rounds):
        call()  # type: ignore[operator]
    total = (time.perf_counter() - started) * 1000.0
    print(f"{label}: {total / rounds:.3f} ms/call ({total:.1f} ms over {rounds})")
    return total / rounds


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["THERAPY_DATA_DIR"] = tmp
        seed = MemoryStore(Path(tmp))
        session_id = seed.create_session()
        for index in range(2):
            seed.add_turn(session_id, "user", "voice", "en", f"turn {index}")

        fresh = _time(
            "poll, fresh store (what the test does)", _user_turn_count_fresh_store, 200
        )
        shared = _time(
            "poll, shared store (schema paid once)",
            lambda: _user_turn_count_shared(seed),
            200,
        )
        print(f"schema work per poll: {fresh - shared:.2f} ms of {fresh:.2f} ms")

        # Arm 3: how long a write takes with the poll loop running beside it,
        # which is the contention the test is actually exposed to.
        stop = threading.Event()

        def poll() -> None:
            while not stop.is_set():
                _user_turn_count_fresh_store()
                time.sleep(0.02)

        writer_alone = _time(
            "add_turn, no poller",
            lambda: seed.add_turn(session_id, "user", "voice", "en", "w"),
            40,
        )
        pollers = [threading.Thread(target=poll, daemon=True) for _ in range(1)]
        for thread in pollers:
            thread.start()
        try:
            writer_contended = _time(
                "add_turn, one poller running",
                lambda: seed.add_turn(session_id, "user", "voice", "en", "w"),
                40,
            )
        finally:
            stop.set()
            for thread in pollers:
                thread.join(timeout=2.0)
        print(
            f"write slowdown under the waiter: {writer_contended / writer_alone:.2f}x"
        )


if __name__ == "__main__":
    main()
