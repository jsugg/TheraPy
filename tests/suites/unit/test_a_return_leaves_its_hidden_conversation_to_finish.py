"""A return leaves what its hidden conversation still owed to that conversation (R34).

C2 §5.4 with T12 retired. Pure code, as main's metadata is: each test drives
`DispatchState` with the offers and events a page and a worker would cause, and reads
the commands it answers with.

- **T5b:** a commit of the same session retires the conversation it replaces
  (`same_session`) and sends nothing else: that conversation keeps its accepted work,
  finishes and lands it. One already departing gets nothing at all. Another session's
  commit preempts, and neither does a commit whose owner already left (T5d).
- **An owner-left reaching the return** names only what the page named.
"""

from __future__ import annotations

import pytest

from therapy.voice.contracts import OfferOrderingToken, PageRef
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Commit,
    DispatchState,
    Effect,
    Incarnation,
    Offer,
    OwnerLeft,
    PcId,
    PromoteGrant,
    Reserved,
    Retire,
    SessionId,
    Slot,
    SlotId,
    SlotState,
    WorkerIndex,
)

pytestmark = pytest.mark.unit

_ALICE = AccountId("alice")
_SESSION = SessionId("the-session")
_OTHER_SESSION = SessionId("another-session")
_PAGE = "the-page"
_TURN = "turn-u"


def _pool() -> DispatchState:
    state = DispatchState(worker_count=2, resume_grace_s=5.0)
    for index in (1, 2):
        state.worker_warm(WorkerIndex(index), Incarnation(f"incarnation-{index}"))
    return state


def _offered(state: DispatchState, sequence: int, session: SessionId) -> SlotId:
    outcome = state.offer(
        Offer(
            account=_ALICE,
            session=session,
            pc_id=None,
            ordering=OfferOrderingToken(_PAGE, sequence),
            shows_ack=True,
            now=0.0,
        )
    )
    assert isinstance(outcome, Reserved), outcome
    return outcome.slot


def _pc(slot: SlotId) -> PcId:
    return PcId(f"pc-{slot}")


def _committing(state: DispatchState, slot: SlotId) -> None:
    state.answered(slot, _pc(slot), v=1)
    (grant,) = state.peer_connected(slot, v=2)
    assert isinstance(grant, PromoteGrant)
    (commit,) = state.built(slot, g=grant.g, v=3, lease_g=7)
    assert isinstance(commit, Commit)


def _live(state: DispatchState, sequence: int, session: SessionId = _SESSION) -> SlotId:
    slot = _offered(state, sequence, session)
    _committing(state, slot)
    state.committed(slot, v=4)
    assert _slot(state, slot).state is SlotState.LIVE
    return slot


def _slot(state: DispatchState, slot: SlotId) -> Slot:
    found = state.slot(slot)
    assert found is not None, f"slot {slot} is over"
    return found


def _returned(state: DispatchState, sequence: int) -> tuple[SlotId, tuple[Effect, ...]]:
    """The page offers the session again and that conversation commits (T5b)."""
    back = _offered(state, sequence, _SESSION)
    _committing(state, back)
    return back, state.committed(back, v=4)


def _left(
    state: DispatchState, sequence: int, pc_id: PcId | None
) -> tuple[Effect, ...]:
    return state.owner_left(
        _ALICE,
        page=PageRef(_PAGE, sequence),
        pc_id=pc_id,
        named_turn_ids=(_TURN,),
    ).effects


def _told(effects: tuple[Effect, ...], slot: SlotId) -> OwnerLeft:
    (told,) = [
        effect
        for effect in effects
        if isinstance(effect, OwnerLeft) and effect.to.slot == slot
    ]
    return told


def test_a_return_to_the_same_session_retires_the_hidden_conversation_only() -> None:
    """T5b, R34: the retire is the only command, so the hidden conversation keeps its
    accepted work and departs owing it. Reddening value: any effect beside the retire
    (T12's `ReleaseTurns` at `ae1acd1`)."""
    state = _pool()
    hidden = _live(state, 1)
    _left(state, 1, _pc(hidden))

    back, effects = _returned(state, 2)

    assert effects == (
        Retire(
            to=_slot(state, hidden).address,
            cause="same_session",
            replaced_by_pc_id=_pc(back),
        ),
    )
    assert _slot(state, hidden).state is SlotState.RETIRING


def test_a_departing_conversation_of_the_session_is_left_to_finish() -> None:
    """R34: a hidden conversation already departing gets no command at the return's
    commit; it finishes and lands what it owes. Reddening value: any effect
    (`ReleaseTurns` at `ae1acd1`)."""
    state = _pool()
    hidden = _live(state, 1)
    _left(state, 1, _pc(hidden))
    state.departure_started(hidden, v=6)
    assert _slot(state, hidden).state is SlotState.DEPARTING

    _, effects = _returned(state, 2)

    assert effects == ()
    assert _slot(state, hidden).state is SlotState.DEPARTING


def test_a_commit_of_another_session_hands_nothing_off() -> None:
    """The hand-off is the session's: another conversation preempts, and takes nothing."""
    state = _pool()
    hidden = _live(state, 1)
    other = _offered(state, 2, _OTHER_SESSION)
    _committing(state, other)

    effects = state.committed(other, v=4)

    assert effects == (
        Retire(
            to=_slot(state, hidden).address,
            cause="preempted",
            replaced_by_pc_id=_pc(other),
        ),
    )


def test_a_commit_whose_owner_left_while_it_was_promoted_takes_nothing() -> None:
    """T5d: a return the owner left again before it committed departs, and the hidden
    conversation keeps its own answer: the commit sends nothing."""
    state = _pool()
    hidden = _live(state, 1)
    _left(state, 1, _pc(hidden))
    back = _offered(state, 2, _SESSION)
    _committing(state, back)
    _left(state, 2, _pc(back))

    effects = state.committed(back, v=4)

    assert effects == ()
    assert _slot(state, back).state is SlotState.DEPARTING
    assert _slot(state, hidden).state is SlotState.LIVE


def test_a_second_return_retires_the_first_and_leaves_the_hidden_one_alone() -> None:
    """Return after return: C's commit retires B, the session's conversation, and sends
    A, still going away with U, nothing. Reddening value: any command to A."""
    state = _pool()
    hidden = _live(state, 1)
    _left(state, 1, _pc(hidden))
    first_back, _ = _returned(state, 2)
    state.departure_started(hidden, v=6)
    _left(state, 2, _pc(first_back))

    second_back, effects = _returned(state, 3)

    assert effects == (
        Retire(
            to=_slot(state, first_back).address,
            cause="same_session",
            replaced_by_pc_id=_pc(second_back),
        ),
    )
    assert _slot(state, hidden).state is SlotState.DEPARTING


def test_an_owner_left_reaching_the_return_names_only_what_the_page_named() -> None:
    """§5.2: the return's owner-left carries the page's named turns and nothing a
    hand-off released, since none does. Reddening value: any other field value."""
    state = _pool()
    hidden = _live(state, 1)
    _left(state, 1, _pc(hidden))
    back, _ = _returned(state, 2)

    hide = _left(state, 2, _pc(back))

    assert _told(hide, back) == OwnerLeft(
        to=_slot(state, back).address,
        page_seq=2,
        named_turn_ids=(_TURN,),
        route_unseen=True,
        deferred=False,
    )
