"""Whether this process may still make a durable write (C2 §3, Restart; R31).

A conversation worker lives on its main's word. Once main's control stream ends,
nothing it decided may land anywhere: no turn, no audio, no reply, no claim
released, no closing written. What was owed stays owed, and main's next boot
recovers it (catch-up, intake recovery). Main itself never revokes this.

The supersession fence (`therapy.voice.fence`) is per session and lets accepted
work finish; this one is per process and terminal.

**The boundary is revocation (R31).** A worker revokes the fence the moment it
observes main's loss. A durable write already holding the fence then may finish:
an atomic SQLite commit cannot be undone mid-flight, so `revoke` waits for at most
that one, and the worker's hard exit bounds the wait. Once `revoke` has returned,
nothing lands. A write never holds the fence while it waits for SQLite's write
lock, so a write blocked there when main goes is refused, never waited for.

**What it covers:** every durable side effect of conversation state:
- SQLite commits through `FencedConnection`: `commit`, a `with connection` block,
  and `executescript`, which runs as one transaction with a fenced commit;
- DDL and initialization or migration writes, which run inside an explicit
  transaction so that they too end in a fenced commit;
- files a worker publishes (`durable`): the WAV archive's `os.replace`, the
  tombstone key, research artifacts.

**What it does not cover (R31):** the interaction journal (capture), which records
what happened and never changes conversation state or catch-up; and SQLite WAL
checkpoints, which are maintenance with no new logical data.

`WRITES` is read at every use, never bound at import, so whoever stands in for a
process (a test hosting several in one) can give each its own.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
from types import TracebackType
from typing import Final, Literal

_STATEMENT_END: Final = ";"
#: What a statement is not, if it has nothing else.
_BLANK: Final = " \t\r\n;"


class DurableWritesRevoked(RuntimeError):
    """A write reached its commit after this process's main was gone; nothing landed."""


class WriteFence:
    """One process's permission to write durably, revoked once and for good.

    Reentrant: a file published inside a transaction holds it through that
    transaction's commit, as one write.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._revoked = False

    @property
    def permitted(self) -> bool:
        return not self._revoked

    def revoke(self) -> None:
        """From now on nothing lands; a write holding the fence now finishes first."""
        with self._lock:
            self._revoked = True

    @contextmanager
    def committing(self) -> Generator[bool]:
        """Whether a commit may land, held still until the caller has committed."""
        with self._lock:
            yield not self._revoked


#: This process's fence.
WRITES = WriteFence()


def writes_permitted() -> bool:
    """Whether this process may still start a durable write."""
    return WRITES.permitted


@contextmanager
def durable() -> Generator[None]:
    """Hold the fence across one durable side effect, a file's publication say.

    Refused with `DurableWritesRevoked` once revoked; until the block ends,
    revocation waits for it. Never wrap a wait for SQLite's lock in it.
    """
    with WRITES.committing() as permitted:
        if not permitted:
            raise DurableWritesRevoked("this process's main is gone")
        yield


def _statements(script: str) -> Iterator[str]:
    """Each complete statement of `script`, as SQLite parses one (triggers included)."""
    pending = ""
    for piece in script.split(_STATEMENT_END):
        pending += piece + _STATEMENT_END
        if sqlite3.complete_statement(pending):
            if pending.strip(_BLANK):
                yield pending
            pending = ""
    if pending.strip(_BLANK):
        raise sqlite3.ProgrammingError("the script ends inside a statement")


class FencedConnection(sqlite3.Connection):
    """A product-database connection whose every commit asks `WRITES` first.

    Used as `sqlite3.connect(..., factory=FencedConnection)`. A refused commit rolls
    the transaction back and raises `DurableWritesRevoked`; a connection with no
    transaction open commits nothing and is never refused.
    """

    def commit(self) -> None:
        if not self.in_transaction:
            super().commit()
            return
        with WRITES.committing() as permitted:
            if permitted:
                super().commit()
                return
            super().rollback()
        raise DurableWritesRevoked("this process's main is gone")

    def executescript(self, sql_script: str, /) -> sqlite3.Cursor:
        """The script as one transaction ending in a fenced commit.

        `sqlite3`'s own runs each statement in autocommit, past any fence. Like it,
        this commits a transaction already open first. The write lock is waited for
        at `BEGIN IMMEDIATE`, before the fence is asked.
        """
        self.commit()
        cursor = self.execute("BEGIN IMMEDIATE")
        try:
            for statement in _statements(sql_script):
                cursor = self.execute(statement)
        except BaseException:
            with suppress(sqlite3.Error):
                super().rollback()
            raise
        self.commit()
        return cursor

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> Literal[False]:
        if exc_type is not None or not self.in_transaction:
            return super().__exit__(exc_type, exc_value, traceback)
        try:
            self.commit()
        except DurableWritesRevoked:
            raise
        except BaseException:
            # As the base context manager does: a failed commit unlocks the database.
            with suppress(sqlite3.Error):
                super().rollback()
            raise
        return False
