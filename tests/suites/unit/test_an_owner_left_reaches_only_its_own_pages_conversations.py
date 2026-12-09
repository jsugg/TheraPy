"""An owner-left reaches the conversations of the page that sent it, and no others (C2 §5.1-5.2).

Pure code, as main's metadata is: each test drives `DispatchState` with the offers
and events a page and a worker would cause, then reads whom an owner-left names.

- **LD2, page absent:** a hang-up with no page id is today's, and reaches the
  account's committed conversation, or the retiring one.
- **Page unknown:** a page id main never saw offer reaches nothing.
- **Page known:** its own slots, those offered at or before the sequence it had
  reached when it hid (the seq filter), each in its own way: an attempt with no
  peer yet is cancelled (T3); one being promoted is told it may not go live
  (T5d); any other is told the owner left, and its worker decides (LD7).
- **LD5:** an offer the page made before it hid is still admitted.
"""

from __future__ import annotations

import pytest

from therapy.voice.contracts import OfferOrderingToken, PageRef
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Cancel,
    Commit,
    DispatchState,
    Effect,
    Incarnation,
    Offer,
    OwnerLeft,
    PageLeft,
    PageStanding,
    PcId,
    PromoteGrant,
    Reserved,
    Retire,
    SessionId,
    SlotId,
    SlotState,
    WorkerIndex,
)

pytestmark = pytest.mark.unit

_ALICE = AccountId("alice")
_SESSION = SessionId("the-session")
_FIRST_PAGE = "first-page"
_SECOND_PAGE = "second-page"


def _pool() -> DispatchState:
    state = DispatchState(worker_count=2, resume_grace_s=5.0)
    for index in (1, 2):
        state.worker_warm(WorkerIndex(index), Incarnation(f"incarnation-{index}"))
    return state


def _offered(
    state: DispatchState,
    page: str,
    sequence: int,
    session: SessionId | None = None,
) -> SlotId:
    outcome = state.offer(
        Offer(
            account=_ALICE,
            session=session,
            pc_id=None,
            ordering=OfferOrderingToken(page, sequence),
            shows_ack=False,
            now=0.0,
        )
    )
    assert isinstance(outcome, Reserved), outcome
    return outcome.slot


def _pc(slot: SlotId) -> PcId:
    return PcId(f"pc-{slot}")


def _pending(state: DispatchState, slot: SlotId) -> None:
    state.answered(slot, _pc(slot), v=1)


def _promoting(state: DispatchState, slot: SlotId) -> PromoteGrant:
    _pending(state, slot)
    (grant,) = state.peer_connected(slot, v=2)
    assert isinstance(grant, PromoteGrant)
    return grant


def _committing(state: DispatchState, slot: SlotId) -> None:
    grant = _promoting(state, slot)
    (commit,) = state.built(slot, g=grant.g, v=3, lease_g=7)
    assert isinstance(commit, Commit)


def _live(state: DispatchState, page: str, sequence: int) -> SlotId:
    slot = _offered(state, page, sequence, _SESSION)
    _committing(state, slot)
    state.committed(slot, v=4)
    assert _state_of(state, slot) is SlotState.LIVE
    return slot


def _state_of(state: DispatchState, slot: SlotId) -> SlotState | None:
    found = state.slot(slot)
    return None if found is None else found.state


def _left(
    state: DispatchState,
    page: PageRef | None,
    *,
    pc_id: PcId | None = None,
    named: tuple[str, ...] = (),
) -> PageLeft:
    return state.owner_left(_ALICE, page=page, pc_id=pc_id, named_turn_ids=named)


def _told(effects: tuple[Effect, ...]) -> dict[SlotId, OwnerLeft]:
    return {
        effect.to.slot: effect for effect in effects if isinstance(effect, OwnerLeft)
    }


def test_an_owner_left_naming_no_page_reaches_the_accounts_committed_conversation() -> (
    None
):
    """LD2: what a page that predates S9 gets, unchanged."""
    state = _pool()
    live = _live(state, _FIRST_PAGE, 1)

    left = _left(state, None, pc_id=_pc(live), named=("t1",))

    assert left.standing is PageStanding.ABSENT
    told = _told(left.effects)
    assert list(told) == [live]
    assert told[live].route_unseen
    assert told[live].named_turn_ids == ("t1",)
    assert not told[live].deferred


def test_an_owner_left_naming_no_page_reaches_nothing_when_nothing_is_committed() -> (
    None
):
    state = _pool()
    attempt = _offered(state, _FIRST_PAGE, 1)
    _pending(state, attempt)

    left = _left(state, None)

    assert left.standing is PageStanding.ABSENT
    assert left.effects == ()
    assert _state_of(state, attempt) is SlotState.PENDING


def test_an_owner_left_from_a_page_main_never_saw_offer_reaches_nothing() -> None:
    """The second device that only read a conversation, then closed."""
    state = _pool()
    live = _live(state, _FIRST_PAGE, 1)

    left = _left(state, PageRef(_SECOND_PAGE, 0))

    assert left.standing is PageStanding.UNKNOWN
    assert left.effects == ()
    assert _state_of(state, live) is SlotState.LIVE


def test_an_owner_left_from_a_known_page_reaches_only_its_own_conversations() -> None:
    """A page whose only conversation was replaced reaches none of the account's."""
    state = _pool()
    replaced = _live(state, _SECOND_PAGE, 1)
    live = _live(state, _FIRST_PAGE, 1)
    assert _state_of(state, replaced) is SlotState.RETIRING
    state.retired(replaced, now=0.0)

    left = _left(state, PageRef(_SECOND_PAGE, 1))

    assert left.standing is PageStanding.KNOWN
    assert left.effects == ()
    assert _state_of(state, live) is SlotState.LIVE


def test_the_seq_filter_leaves_an_offer_made_after_the_page_hid_alone() -> None:
    """Only slots offered at or before the sequence the page had reached at hide."""
    state = _pool()
    live = _live(state, _FIRST_PAGE, 1)
    later = _offered(state, _FIRST_PAGE, 3, _SESSION)
    _pending(state, later)

    left = _left(state, PageRef(_FIRST_PAGE, 2), pc_id=_pc(live))

    assert left.standing is PageStanding.KNOWN
    assert list(_told(left.effects)) == [live]
    assert _state_of(state, later) is SlotState.PENDING
    assert not any(isinstance(effect, Cancel) for effect in left.effects)


def test_a_known_page_cancels_its_unconnected_attempts_and_tells_the_rest() -> None:
    """T3 for an attempt with no peer yet; `route_unseen` for the named peer only."""
    state = _pool()
    live = _live(state, _FIRST_PAGE, 1)
    attempt = _offered(state, _FIRST_PAGE, 2, _SESSION)
    _pending(state, attempt)

    left = _left(state, PageRef(_FIRST_PAGE, 2), pc_id=_pc(attempt), named=("t",))

    told = _told(left.effects)
    assert list(told) == [live]
    assert not told[live].route_unseen
    assert told[live].named_turn_ids == ("t",)
    cancels = [effect for effect in left.effects if isinstance(effect, Cancel)]
    assert [cancel.to.slot for cancel in cancels] == [attempt]
    assert _state_of(state, attempt) is SlotState.CANCELLING


def test_a_reserved_attempt_holds_its_cancel_until_its_answer() -> None:
    """§5.3 RESERVED: the cancel waits for the `negotiate` still running (I9)."""
    state = _pool()
    attempt = _offered(state, _FIRST_PAGE, 1)

    left = _left(state, PageRef(_FIRST_PAGE, 1))

    assert left.effects == ()
    assert _state_of(state, attempt) is SlotState.CANCELLING
    (cancel,) = state.answered(attempt, _pc(attempt), v=1)
    assert isinstance(cancel, Cancel)


@pytest.mark.parametrize("stage", ["promoting", "committing"])
def test_an_attempt_being_promoted_is_told_the_owner_left_before_it_went_live(
    stage: str,
) -> None:
    """T5d: told so, it commits only to depart, and preempts nobody."""
    state = _pool()
    other_device = _live(state, _SECOND_PAGE, 1)
    attempt = _offered(state, _FIRST_PAGE, 1, _SESSION)
    if stage == "promoting":
        _promoting(state, attempt)
    else:
        _committing(state, attempt)

    left = _left(state, PageRef(_FIRST_PAGE, 1), pc_id=_pc(attempt))

    told = _told(left.effects)
    assert list(told) == [attempt]
    assert told[attempt].deferred
    assert told[attempt].route_unseen
    if stage == "promoting":
        grant = state.slot(attempt)
        assert grant is not None
        assert grant.g is not None
        (commit,) = state.built(attempt, g=grant.g, v=3, lease_g=7)
        assert isinstance(commit, Commit)
    effects = state.committed(attempt, v=4)

    assert not any(isinstance(effect, Retire) for effect in effects)
    assert _state_of(state, attempt) is SlotState.DEPARTING
    assert _state_of(state, other_device) is SlotState.LIVE
    assert state.session_owner(_ALICE, _SESSION) == other_device
    assert state.current_attempt(_ALICE) is None


def test_an_offer_made_before_the_hide_is_still_admitted() -> None:
    """LD5: the owner-left records no sequence, so no pre-hide offer is stale."""
    state = _pool()
    _live(state, _FIRST_PAGE, 1)
    _left(state, PageRef(_FIRST_PAGE, 2))

    late = state.offer(
        Offer(
            account=_ALICE,
            session=_SESSION,
            pc_id=None,
            ordering=OfferOrderingToken(_FIRST_PAGE, 2),
            shows_ack=False,
            now=0.0,
        )
    )

    assert isinstance(late, Reserved), late


# §5.4: whom main counts as watching an answer land, after an owner-left.


def test_a_page_whose_owner_left_stops_attending_and_its_return_attends_again() -> None:
    """§5.4's attended slots: LIVE, and no owner-left since the page's last return.
    The slot reached is marked at the resolution, before its worker says anything,
    so an answer landing in between is not counted as watched; the page's return is
    a new attempt, which no earlier owner-left reached. Another page of the session
    is untouched. Mutation: attend every LIVE slot -> the left one still attends ->
    RED."""
    state = _pool()
    first = _live(state, _FIRST_PAGE, 1)
    assert [slot.id for slot in state.attending(_ALICE, _SESSION)] == [first]

    left = _left(state, PageRef(_FIRST_PAGE, 1))

    assert left.targets == (first,)
    assert _state_of(state, first) is SlotState.LIVE, "main moved it before the worker"
    assert state.attending(_ALICE, _SESSION) == ()
    returned = _live(state, _FIRST_PAGE, 2)
    assert [slot.id for slot in state.attending(_ALICE, _SESSION)] == [returned]


def test_an_owner_left_naming_no_page_unattends_the_conversation_it_reaches() -> None:
    """LD2's one conversation is marked too, and an unknown page marks nothing."""
    state = _pool()
    live = _live(state, _FIRST_PAGE, 1)

    unknown = _left(state, PageRef(_SECOND_PAGE, 1))
    still = [slot.id for slot in state.attending(_ALICE, _SESSION)]
    absent = _left(state, None)

    assert (unknown.targets, still) == ((), [live])
    assert absent.targets == (live,)
    assert state.attending(_ALICE, _SESSION) == ()
