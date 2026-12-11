"""One destructive data operation at a time, ended only by the one that began it.

C2 LD19 and §6.1. Restore reserves a slot through upload and validation,
then freezes new voice admissions while existing calls drain and it applies.
Delete-all holds the conversation freeze from its live-session check through
the destructive work. Only the holder's token releases either reservation.

Framework-free, and thread-safe: the token is taken on the event loop and may be
handed back from wherever the operation ends.
"""

from __future__ import annotations

import threading
from typing import final


@final
class FreezeToken:
    """The opaque identity of one freeze, held by the operation that took it."""

    __slots__ = ()


class DestructiveFreeze:
    """At most one holder; only that holder's token releases it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holder: FreezeToken | None = None

    @property
    def held(self) -> bool:
        """Whether a destructive operation holds the freeze now."""
        return self._holder is not None

    def acquire(self) -> FreezeToken | None:
        """Take the freeze with a fresh token, or None while another holds it."""
        with self._lock:
            if self._holder is not None:
                return None
            self._holder = FreezeToken()
            return self._holder

    def release(self, token: FreezeToken) -> bool:
        """End the freeze if `token` holds it; any other token changes nothing."""
        with self._lock:
            if self._holder is not token:
                return False
            self._holder = None
            return True
