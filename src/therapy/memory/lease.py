"""Session lease generations (C2 LD20, G6).

A start that commits to a session hands the session a new lease, and every
finalizer write lands only under the lease that finalizer started with. The
fence is only as good as the uniqueness of each new lease, across process
restarts included.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

_COUNTER_BITS = 32


class LeaseSource(Protocol):
    """Where a commit's lease comes from: a clock, or main having minted it."""

    def mint(self) -> int: ...


@dataclass(frozen=True, slots=True)
class GrantedLease:
    """The one lease main minted for a worker's commit (C2 §3, G6)."""

    lease_g: int

    def mint(self) -> int:
        return self.lease_g


@dataclass(frozen=True, slots=True)
class SessionStanding:
    """A session's row as a closing reads it at once: its lease, and whether it is open.

    A row not stored reads lease 0 and closed: there is nothing to close.
    """

    lease_g: int
    is_open: bool
    is_stored: bool = True


class LeaseClock:
    """Mints lease generations that keep growing across process restarts.

    `(boot_epoch << 32) | counter`. The epoch is a durable counter taken once
    per process start (`MemoryStore.next_boot_epoch`), so a lease minted after
    a restart outranks every lease minted before it with no per-session read.
    """

    def __init__(self, boot_epoch: int) -> None:
        # SQLite integers are signed 64-bit.
        if not 0 < boot_epoch < 1 << (63 - _COUNTER_BITS):
            raise ValueError("boot_epoch does not fit a lease generation")
        self._epoch = boot_epoch << _COUNTER_BITS
        self._minted = 0
        self._lock = threading.Lock()

    def mint(self) -> int:
        """The next lease generation of this process start."""
        with self._lock:
            if self._minted == (1 << _COUNTER_BITS) - 1:
                raise OverflowError("this process start has minted every lease")
            self._minted += 1
            return self._epoch | self._minted
