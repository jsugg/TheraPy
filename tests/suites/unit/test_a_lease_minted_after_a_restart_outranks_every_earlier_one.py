"""A lease minted after a restart outranks every lease minted before it (C2 G6).

Under R1 a compare-and-set a start loses is a failed commit, so an epoch that did
not grow would fail every resume after a restart. Two `LeaseClock`s on one database
are two process starts of one data directory.
"""

from __future__ import annotations

from pathlib import Path

from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock


def test_the_second_process_starts_leases_outrank_the_firsts(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    first = LeaseClock(store.next_boot_epoch())
    before_the_restart = [first.mint() for _ in range(3)]
    assert store.commit_session_lease(session, before_the_restart[-1])

    second = LeaseClock(MemoryStore(tmp_path).next_boot_epoch())
    after_the_restart = second.mint()

    print(f"[g6] before={before_the_restart} after={after_the_restart}")
    assert after_the_restart > max(before_the_restart)
    assert store.commit_session_lease(session, after_the_restart), "a resume failed"
    assert store.session_lease(session) == after_the_restart
    assert not store.commit_session_lease(session, first.mint()), "the old clock won"
