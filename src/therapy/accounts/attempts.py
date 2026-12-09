"""Failed password attempts, counted per email address and per client, in memory.

Password-reset requests are counted the same way, every request a "failure",
under their own ``reset-email:`` and ``reset-client:`` keys and limits.

Each key keeps the times of its failures in the last ``WINDOW_SECONDS``; at
the limit it waits until the oldest one leaves the window. An attempt holds a
slot from ``reserve`` to ``release``, so simultaneous attempts cannot pass the
limit before their failures are recorded. Each kind of key (the part before
its colon) has its own table of at most ``_MAX_KEYS`` keys; a full table drops
expired keys, then the oldest key that is neither locked nor in use, and when
every key is locked a new key waits. The counts are per process and start empty
when the app restarts.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Final

WINDOW_SECONDS: Final = 900.0
EMAIL_FAILURES: Final = 5
CLIENT_FAILURES: Final = 20
RESET_EMAIL_REQUESTS: Final = 3
RESET_CLIENT_REQUESTS: Final = 10
_MAX_KEYS: Final = 4096

_clock: Callable[[], float] = time.monotonic
_tables: dict[str, OrderedDict[str, deque[float]]] = {}
_pending: dict[str, int] = {}
_guard = threading.Lock()


def _kind(key: str) -> str:
    return key.split(":", 1)[0]


def _limit(key: str) -> int:
    return {
        "email": EMAIL_FAILURES,
        "reset-email": RESET_EMAIL_REQUESTS,
        "reset-client": RESET_CLIENT_REQUESTS,
    }.get(_kind(key), CLIENT_FAILURES)


def _table(key: str) -> OrderedDict[str, deque[float]]:
    return _tables.setdefault(_kind(key), OrderedDict())


def _recent(key: str, now: float) -> deque[float] | None:
    table = _table(key)
    times = table.get(key)
    if times is None:
        return None
    while times and now - times[0] >= WINDOW_SECONDS:
        times.popleft()
    if not times:
        del table[key]
        return None
    return times


def _wait(key: str, now: float) -> float:
    times = _recent(key, now)
    failures = 0 if times is None else len(times)
    if failures + _pending.get(key, 0) < _limit(key):
        return 0.0
    if times is not None and failures >= _limit(key):
        return times[0] + WINDOW_SECONDS - now
    return 1.0


def _evictable(table: OrderedDict[str, deque[float]]) -> str | None:
    for key, times in table.items():
        if len(times) < _limit(key) and key not in _pending:
            return key
    return None


def _room(key: str, now: float) -> float:
    """Seconds until a new ``key`` fits in its table; 0 when it does now."""
    table = _table(key)
    if key in table or len(table) < _MAX_KEYS:
        return 0.0
    for kept in list(table):
        _recent(kept, now)
    if len(table) < _MAX_KEYS or _evictable(table) is not None:
        return 0.0
    return min(
        (times[0] + WINDOW_SECONDS - now for times in table.values()), default=1.0
    )


def retry_after(*keys: str) -> int | None:
    """Seconds until any of ``keys`` may try again, or ``None`` if all may now."""
    now = _clock()
    with _guard:
        wait = max((_wait(key, now) for key in keys), default=0.0)
    return max(1, math.ceil(wait)) if wait > 0 else None


def reserve(*keys: str) -> int | None:
    """Hold an attempt for each of ``keys``; otherwise seconds until one may."""
    now = _clock()
    with _guard:
        wait = max((max(_wait(key, now), _room(key, now)) for key in keys), default=0.0)
        if wait > 0:
            return max(1, math.ceil(wait))
        for key in keys:
            _pending[key] = _pending.get(key, 0) + 1
    return None


def release(*keys: str) -> None:
    with _guard:
        for key in keys:
            left = _pending.get(key, 0) - 1
            if left > 0:
                _pending[key] = left
            else:
                _pending.pop(key, None)


def failed(*keys: str) -> None:
    now = _clock()
    with _guard:
        for key in keys:
            table = _table(key)
            times = _recent(key, now)
            if times is None:
                if len(table) >= _MAX_KEYS:
                    for kept in list(table):
                        _recent(kept, now)
                while len(table) >= _MAX_KEYS:
                    victim = _evictable(table)
                    if victim is None:
                        break
                    del table[victim]
                times = deque[float](maxlen=_limit(key))
            times.append(now)
            table[key] = times
            table.move_to_end(key)


def succeeded(key: str) -> None:
    with _guard:
        _table(key).pop(key, None)


def reset() -> None:
    with _guard:
        _tables.clear()
        _pending.clear()
