"""A finalizer that stands aside for a starting resume still closes the session.

C2 §6.2 and LD20. The owner's finalizer must not close a session another
pipeline is resuming, so it stands aside while that start is in flight. Standing
aside is a deferral, not a loss: if the start then fails, the session is still
the owner's to close, and it must be closed exactly once.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from tests.utils.type_contracts import MetricCall
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.finalizer import (
    drain_session_finalizers,
    finalize_owned_session,
    register_session_finalizer,
)
from therapy.observability.context import current_trace_context
from therapy.voice import live

#: Far beyond one finalization of an empty session.
_WITHIN_S = 10.0


def test_a_finalizer_that_stood_aside_for_a_failed_resume_still_closes_the_session(
    data_dir: Path, metric_calls: list[MetricCall]
) -> None:
    """A owns S and its finalizer starts while B's resume of S is starting; B fails.

    B's failure is settled as a pipeline settles one (`live.abandon`, and a
    finalizer of its own only if it is kept). The session is then closed once,
    by A's finalizer: an empty one is discarded.
    """
    del data_dir  # the fixture's isolation is its effect
    store = MemoryStore()
    session_id = store.create_session()

    def finalizer_for(owner: object) -> None:
        parent = current_trace_context()
        register_session_finalizer(
            session_id,
            owner,
            finalize_owned_session(
                session_id,
                store=store,
                user_model=UserModel(),
                owner=owner,
                test_mode=True,
                parent_trace_id=parent.trace_id,
                parent_span_id=parent.span_id,
            ),
        )

    async def scenario() -> tuple[list[str | None], bool, bool]:
        owner = live.claim(session_id)
        resuming = live.register(session_id)
        finalizer_for(owner)
        # One loop turn: the owner's finalizer has run as far as it can on its own.
        await asyncio.sleep(0)
        if live.abandon(session_id, resuming):
            finalizer_for(resuming)
        await drain_session_finalizers(_WITHIN_S)
        finalized = [
            attrs.get("outcome")
            for name, _value, attrs in metric_calls
            if name == "therapy_session_finalizations_total"
            and attrs.get("artifact") == "session"
        ]
        return finalized, live.is_active(session_id), store.has_session(session_id)

    finalized, held, exists = asyncio.run(scenario())

    print(f"[stand-aside] finalized={finalized} held={held} exists={exists}")
    assert (finalized, held, exists) == (["empty_deleted"], False, False)
