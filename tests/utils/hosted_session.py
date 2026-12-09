"""A session held in main's metadata, as a conversation in a worker leaves it (LD15).

Main's `live` knows nothing of a hosted conversation, so a test of main's liveness
checks arranges this instead. It is the real dispatcher and the real T1 with no worker
behind them: nothing here imports pipecat, so these tests stay in the host half.
A conversation that actually runs is `hosted_workers`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime

import pytest

from therapy.memory.lease import LeaseClock, SessionStanding
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import PushLedger
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    Offer,
    Reserved,
    SessionId,
    WorkerIndex,
)
from therapy.voice.workers.dispatcher import WorkerDispatcher


def _no_push(session_id: str) -> int:
    del session_id
    return 0


def _no_claims(pc_id: str) -> tuple[str, ...]:
    del pc_id
    return ()


def _owes_nothing(session_id: str) -> frozenset[str]:
    """No voice work is ever accepted here."""
    del session_id
    return frozenset()


def _owing_nobody(accepted_since: datetime, after: str | None, limit: int) -> list[str]:
    """No voice work is ever accepted here."""
    del accepted_since, after, limit
    return []


def _no_attempts(incarnation: str) -> int:
    del incarnation
    return 0


class NoFinalizer:
    """`FinalizerHome` for a test of main's metadata: nothing here is ever closed."""

    def session_standing(self, session_id: str) -> SessionStanding:
        del session_id
        return SessionStanding(lease_g=0, is_open=True)

    def start(self, session_id: str, done: Callable[[], None]) -> None:
        del session_id
        done()

    def cancel(self, session_id: str) -> bool:
        del session_id
        return False


@contextmanager
def hosted_session(session_id: str) -> Generator[WorkerDispatcher]:
    """While this runs, the app's gateway holds `session_id` as a reserved attempt."""
    from therapy.server import app as app_mod

    # A build of the app's own under way lands first, or it would replace the patch
    # below; one that starts later finds the patch and keeps it.
    with app_mod._voice_gateway_built:  # pyright: ignore[reportPrivateUsage]
        pass
    dispatcher = WorkerDispatcher(
        worker_count=1,
        leases=LeaseClock(1),
        ledger=PushLedger(_no_push),
        resume_grace_s=0.0,
        release_claims=_no_claims,
        owes_work=_owes_nothing,
        owing_sessions=_owing_nobody,
        close_attempts=_no_attempts,
        finalizer=NoFinalizer(),
    )
    state = dispatcher._state  # pyright: ignore[reportPrivateUsage]
    state.worker_warm(WorkerIndex(1), Incarnation("hosting"))
    reserved = state.offer(
        Offer(
            account=AccountId(DEFAULT_ACCOUNT_ID),
            session=SessionId(session_id),
            pc_id=None,
            ordering=None,
            shows_ack=False,
            now=0.0,
        )
    )
    assert isinstance(reserved, Reserved)
    dispatcher._publish()  # pyright: ignore[reportPrivateUsage]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app_mod, "_voice_gateway", dispatcher)
        yield dispatcher
