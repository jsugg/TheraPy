"""Main's slot metadata, as pure code (C2 §2, §4; the pure items of S7f's test).

Nothing here runs a worker: each test drives the state with the events a worker
would send and reads the commands it answers with, as data. Two accounts stand
in for multi-user: a lane is never shared, and nothing of one reaches the other.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from therapy.voice.contracts import OfferOrderingToken
from therapy.voice.workers.dispatch_state import (
    AccountId,
    AssignmentRule,
    Cancel,
    ClosePeer,
    Commit,
    DispatchState,
    Effect,
    Incarnation,
    NamedPeer,
    Negotiate,
    Offer,
    OfferOutcome,
    PcId,
    PromoteGrant,
    Refusal,
    Refused,
    Reserved,
    Retire,
    Route,
    SessionId,
    Slot,
    SlotId,
    SlotState,
    WorkerIndex,
)

_ALICE = AccountId("alice")
_BOB = AccountId("bob")
_CAROL = AccountId("carol")
_FIRST = SessionId("first-session")
_SECOND = SessionId("second-session")
_W1 = WorkerIndex(1)
_W2 = WorkerIndex(2)
_W3 = WorkerIndex(3)
_GRACE_S = 5.0


def _incarnation(worker: WorkerIndex) -> Incarnation:
    return Incarnation(f"incarnation-of-{worker}")


def _pool(workers: int = 2) -> DispatchState:
    state = DispatchState(worker_count=workers, resume_grace_s=_GRACE_S)
    for index in range(1, workers + 1):
        state.worker_warm(WorkerIndex(index), _incarnation(WorkerIndex(index)))
    return state


def _offer(
    account: AccountId = _ALICE,
    session: SessionId | None = None,
    *,
    pc_id: PcId | None = None,
    ordering: OfferOrderingToken | None = None,
    shows_ack: bool = False,
    now: float = 0.0,
) -> Offer:
    return Offer(
        account=account,
        session=session,
        pc_id=pc_id,
        ordering=ordering,
        shows_ack=shows_ack,
        now=now,
    )


def _reserved(outcome: OfferOutcome) -> Reserved:
    assert isinstance(outcome, Reserved), outcome
    return outcome


def _slot(state: DispatchState, slot_id: SlotId) -> Slot:
    slot = state.slot(slot_id)
    assert slot is not None
    return slot


def _pc_id(slot_id: SlotId) -> PcId:
    return PcId(f"pc-{slot_id}")


def _answer(state: DispatchState, slot_id: SlotId) -> None:
    assert state.answered(slot_id, _pc_id(slot_id), v=1) == ()


def _grant(state: DispatchState, slot_id: SlotId) -> PromoteGrant:
    _answer(state, slot_id)
    effects = state.peer_connected(slot_id, v=2)
    assert len(effects) == 1
    grant = effects[0]
    assert isinstance(grant, PromoteGrant)
    return grant


def _commit(state: DispatchState, slot_id: SlotId) -> tuple[Effect, ...]:
    """Drive an attempt from RESERVED through its confirmed commit."""
    grant = _grant(state, slot_id)
    effects = state.built(slot_id, g=grant.g, v=3, lease_g=7)
    assert len(effects) == 1
    assert isinstance(effects[0], Commit)
    return state.committed(slot_id, v=4)


def _live(
    state: DispatchState,
    account: AccountId = _ALICE,
    session: SessionId | None = None,
) -> Reserved:
    reserved = _reserved(state.offer(_offer(account, session)))
    _commit(state, reserved.slot)
    if session is not None:
        state.session_bound(reserved.slot, session)
    return reserved


def _depart_on(state: DispatchState, worker: WorkerIndex, count: int) -> None:
    """Leave `count` departures of throwaway accounts on `worker`."""
    pool = len(state.lanes())
    for round_ in range(count):
        placed = [
            _reserved(state.offer(_offer(AccountId(f"gone-{worker}-{round_}-{n}"))))
            for n in range(pool)
        ]
        for reserved in placed:
            if reserved.worker == worker:
                _commit(state, reserved.slot)
                state.departure_started(reserved.slot, v=5)
            else:
                state.retired(reserved.slot, now=0.0)


# The pure items of the two-account test (S7f).


def test_two_accounts_racing_for_one_lane_reserve_exactly_one() -> None:
    state = _pool(workers=1)

    first = state.offer(_offer(_ALICE))
    second = state.offer(_offer(_BOB))

    assert _reserved(first).worker == _W1
    assert second == Refused(Refusal.WARMING)
    lane = state.lane(_W1)
    assert (lane.account, lane.attempts) == (_ALICE, 1)


def test_a_commit_never_preempts_another_accounts_conversation() -> None:
    state = _pool()
    alice = _live(state, _ALICE)
    bob = _reserved(state.offer(_offer(_BOB)))

    effects = _commit(state, bob.slot)

    assert (alice.worker, bob.worker) == (_W1, _W2)
    assert effects == ()
    assert _slot(state, alice.slot).state is SlotState.LIVE
    assert state.current_attempt(_ALICE) is None


@pytest.mark.parametrize("ended", ["departing", "retired_within_grace"])
def test_rule_two_never_enters_another_accounts_lane(ended: str) -> None:
    state = _pool(workers=3)
    alice = _live(state, _ALICE, _FIRST)
    _live(state, _CAROL)
    filler = _live(state, AccountId("filler"))
    if ended == "departing":
        state.departure_started(alice.slot, v=5)
    else:
        state.retired(alice.slot, now=0.0)
    bob = _live(state, _BOB)
    state.retired(filler.slot, now=0.0)

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert bob.worker == alice.worker == _W1
    assert state.lane(_W1).account == _BOB
    assert (resume.worker, resume.rule) == (_W3, AssignmentRule.FREE_LANE)


def test_rule_two_does_not_fall_back_into_a_taken_lane_with_no_other_lane() -> None:
    state = _pool(workers=2)
    alice = _live(state, _ALICE, _FIRST)
    _live(state, _CAROL)
    state.departure_started(alice.slot, v=5)
    _live(state, _BOB)

    assert state.offer(_offer(_ALICE, _FIRST)) == Refused(Refusal.WARMING)
    assert state.lane(_W1).account == _BOB


def test_a_late_built_commits_nothing_and_leaves_the_conversation_it_replaced() -> None:
    state = _pool()
    alice = _live(state, _ALICE, _FIRST)
    replacement = _reserved(state.offer(_offer(_ALICE)))
    grant = _grant(state, replacement.slot)
    newest = _reserved(state.offer(_offer(_ALICE)))
    cancelled = _slot(state, replacement.slot)

    effects = state.built(replacement.slot, g=grant.g, v=3, lease_g=7)

    assert (replacement.worker, newest.worker) == (_W2, _W2)
    negotiate = newest.effects[-1]
    assert isinstance(negotiate, Negotiate)
    assert negotiate.supersedes == (replacement.slot,)
    assert cancelled.state is SlotState.CANCELLING
    assert effects == (), "its cancel is already on the wire (I9)"
    assert _slot(state, replacement.slot).state is SlotState.CANCELLING
    assert _slot(state, alice.slot).state is SlotState.LIVE
    assert state.current_attempt(_ALICE) == newest.slot
    assert state.session_owner(_ALICE, _FIRST) == alice.slot


def test_a_built_for_a_generation_never_granted_gets_cancel() -> None:
    state = _pool()
    alice = _live(state, _ALICE)
    replacement = _reserved(state.offer(_offer(_ALICE)))
    grant = _grant(state, replacement.slot)

    effects = state.built(replacement.slot, g=grant.g + 1, v=3, lease_g=7)

    assert effects == (Cancel(_slot(state, replacement.slot).address),)
    assert _slot(state, replacement.slot).state is SlotState.CANCELLING
    assert state.current_attempt(_ALICE) is None
    assert _slot(state, alice.slot).state is SlotState.LIVE


def test_a_built_from_a_dead_incarnation_commits_nothing() -> None:
    state = _pool()
    attempt = _reserved(state.offer(_offer(_ALICE)))
    grant = _grant(state, attempt.slot)

    state.worker_dead(attempt.worker, _incarnation(attempt.worker))

    assert state.built(attempt.slot, g=grant.g, v=3, lease_g=7) == ()


# Lanes (§2).


def test_a_departure_leaves_its_lane_free_so_rule_three_beats_rule_four() -> None:
    """Carrier 3's placement: the third conversation joins the departure's worker."""
    state = _pool()
    departing = _live(state, _ALICE)
    live = _live(state, _ALICE)
    state.departure_started(departing.slot, v=5)

    third = _reserved(state.offer(_offer(_ALICE)))

    assert (departing.worker, live.worker) == (_W1, _W2)
    assert (third.worker, third.rule) == (_W1, AssignmentRule.FREE_LANE)
    assert state.lane(_W1).departures == 1


def test_another_accounts_departure_may_share_a_lane() -> None:
    state = _pool(workers=1)
    alice = _live(state, _ALICE)
    state.departure_started(alice.slot, v=5)

    bob = _reserved(state.offer(_offer(_BOB)))

    assert bob.worker == _W1
    lane = state.lane(_W1)
    assert (lane.account, lane.attempts, lane.departures) == (_BOB, 1, 1)


def test_a_retiring_slot_counts_against_neither_capacity_but_keeps_its_account() -> (
    None
):
    state = _pool()
    old = _live(state, _ALICE)
    replacement = _reserved(state.offer(_offer(_ALICE)))
    _commit(state, replacement.slot)

    lane = state.lane(old.worker)

    assert _slot(state, old.slot).state is SlotState.RETIRING
    assert (lane.account, lane.committed, lane.attempts) == (_ALICE, 0, 0)
    assert state.offer(_offer(_BOB)) == Refused(Refusal.WARMING)


def test_a_cancel_held_behind_its_negotiate_frees_nothing_until_it_is_sent() -> None:
    state = _pool()
    held_session = _live(state, _ALICE, _FIRST)
    held = _reserved(state.offer(_offer(_ALICE)))

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert (held.worker, resume.worker) == (_W2, held_session.worker)
    negotiate = resume.effects[0]
    assert isinstance(negotiate, Negotiate)
    assert len(resume.effects) == 1, "no cancel overtakes a running negotiate (I9)"
    assert negotiate.supersedes == ()
    assert _slot(state, held.slot).state is SlotState.CANCELLING
    assert state.lane(_W2).unsent_cancels == 1

    effects = state.answered(held.slot, _pc_id(held.slot), v=1)

    assert effects == (Cancel(_slot(state, held.slot).address),)
    assert state.lane(_W2).unsent_cancels == 1
    state.cancel_sent(held.slot)
    assert state.lane(_W2).unsent_cancels == 0


def test_the_next_negotiate_for_a_lane_lists_its_held_cancel_once() -> None:
    state = _pool()
    departing = _live(state, _ALICE, _FIRST)
    live = _live(state, _ALICE, _SECOND)
    state.departure_started(departing.slot, v=5)
    held = _reserved(state.offer(_offer(_ALICE)))
    resume_live = _reserved(state.offer(_offer(_ALICE, _SECOND)))
    assert (held.worker, resume_live.worker) == (departing.worker, live.worker)

    resume_departing = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    negotiate = resume_departing.effects[-1]
    assert isinstance(negotiate, Negotiate)
    assert resume_departing.worker == departing.worker
    assert negotiate.supersedes == (held.slot,)
    assert state.lane(departing.worker).unsent_cancels == 0
    # Listed, so the answer that was outstanding closes the peer instead (T2).
    answered = state.answered(held.slot, _pc_id(held.slot), v=1)
    assert answered == (ClosePeer(_slot(state, held.slot).address),)
    assert state.route(_ALICE, _pc_id(held.slot)) is not None


def test_a_cancel_counts_until_the_dispatcher_says_it_went_out() -> None:
    state = _pool()
    attempt = _reserved(state.offer(_offer(_ALICE)))
    _answer(state, attempt.slot)

    effects = state.cancel_attempt(attempt.slot)

    assert effects == (Cancel(_slot(state, attempt.slot).address),)
    assert state.current_attempt(_ALICE) is None
    assert state.lane(attempt.worker).unsent_cancels == 1
    state.cancel_sent(attempt.slot)
    assert state.lane(attempt.worker).unsent_cancels == 0


# Assignment (§4).


def test_a_new_conversation_takes_a_warm_free_lane_before_sharing_one() -> None:
    state = _pool()
    live = _live(state, _ALICE)

    second = _reserved(state.offer(_offer(_ALICE)))

    assert (live.worker, second.worker) == (_W1, _W2)
    assert second.rule is AssignmentRule.FREE_LANE


def test_with_no_free_lane_a_conversation_shares_its_accounts_own() -> None:
    state = _pool(workers=1)
    live = _live(state, _ALICE)

    second = _reserved(state.offer(_offer(_ALICE)))

    assert second.worker == live.worker
    assert second.rule is AssignmentRule.SAME_ACCOUNT_LANE


def test_a_session_returns_to_the_worker_serving_it() -> None:
    state = _pool()
    _live(state, _ALICE, _FIRST)
    _live(state, _ALICE, _SECOND)
    second_worker = state.lane(_W2)

    resume = _reserved(state.offer(_offer(_ALICE, _SECOND)))

    assert second_worker.committed == 1
    assert (resume.worker, resume.rule) == (_W2, AssignmentRule.SESSION)


def test_a_session_that_only_gained_its_id_after_commit_still_returns() -> None:
    state = _pool()
    fresh = _reserved(state.offer(_offer(_ALICE)))
    _commit(state, fresh.slot)
    assert state.session_owner(_ALICE, _FIRST) is None

    state.session_bound(fresh.slot, _FIRST)
    resume = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert state.session_owner(_ALICE, _FIRST) == fresh.slot
    assert resume.rule is AssignmentRule.SESSION


def test_a_session_whose_only_slot_departs_returns_past_an_emptier_lane() -> None:
    state = _pool()
    departing = _live(state, _ALICE, _FIRST)
    state.departure_started(departing.slot, v=5)
    _depart_on(state, departing.worker, 1)

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert state.lane(_W1).departures == 2
    assert (resume.worker, resume.rule) == (_W1, AssignmentRule.SESSION)


def test_a_session_retired_within_grace_returns_until_the_grace_ends() -> None:
    state = _pool()
    blocker = _live(state, _BOB)
    retired = _live(state, _ALICE, _FIRST)
    state.retired(blocker.slot, now=0.0)
    state.retired(retired.slot, now=10.0)

    within = _reserved(state.offer(_offer(_ALICE, _FIRST, now=10.0 + _GRACE_S)))
    state.retired(within.slot, now=10.0)
    after = _reserved(state.offer(_offer(_ALICE, _FIRST, now=10.0 + _GRACE_S + 0.01)))

    assert retired.worker == _W2
    assert (within.worker, within.rule) == (_W2, AssignmentRule.SESSION)
    assert (after.worker, after.rule) == (_W1, AssignmentRule.FREE_LANE)


def test_a_running_departure_outranks_an_older_retired_slot_of_its_session() -> None:
    state = _pool()
    first = _live(state, _ALICE, _FIRST)
    blocker = _live(state, _BOB)
    returned = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    _commit(state, returned.slot)
    state.retired(first.slot, now=0.0)
    state.departure_started(returned.slot, v=5)
    state.retired(blocker.slot, now=0.0)

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST, now=1.0)))

    assert returned.worker == _W1
    assert blocker.worker == _W2
    assert state.lane(_W1).departures == 1
    assert (resume.worker, resume.rule) == (_W1, AssignmentRule.SESSION)


def test_a_session_with_two_ended_slots_has_no_single_worker_to_return_to() -> None:
    state = _pool()
    first = _live(state, _ALICE, _FIRST)
    second = _reserved(state.offer(_offer(_ALICE)))
    _commit(state, second.slot)
    state.session_bound(second.slot, _FIRST)
    state.departure_started(first.slot, v=5)
    state.departure_started(second.slot, v=5)

    third = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert third.rule is AssignmentRule.FREE_LANE


def test_a_new_offer_supersedes_the_accounts_attempt_in_its_own_lane() -> None:
    state = _pool()
    first = _reserved(state.offer(_offer(_ALICE)))
    _answer(state, first.slot)

    second = _reserved(state.offer(_offer(_ALICE)))

    assert (second.worker, second.rule) == (first.worker, AssignmentRule.ATTEMPT)
    assert second.effects == (
        Negotiate(
            to=_slot(state, second.slot).address,
            supersedes=(first.slot,),
            ordering=None,
            shows_ack=False,
        ),
    )
    assert state.current_attempt(_ALICE) == second.slot
    assert state.lane(first.worker).attempts == 1


def test_an_attempt_in_another_lane_is_cancelled_ahead_of_the_negotiate() -> None:
    state = _pool()
    live = _live(state, _ALICE, _FIRST)
    attempt = _reserved(state.offer(_offer(_ALICE)))
    _answer(state, attempt.slot)

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert (attempt.worker, resume.worker) == (_W2, live.worker)
    cancel, negotiate = resume.effects
    assert cancel == Cancel(_slot(state, attempt.slot).address)
    assert isinstance(negotiate, Negotiate)
    assert negotiate.supersedes == ()


def test_the_lane_with_the_fewest_departures_wins() -> None:
    state = _pool(workers=3)
    _depart_on(state, _W1, 3)
    _depart_on(state, _W2, 2)

    least = _reserved(state.offer(_offer(_ALICE)))

    assert (state.lane(_W1).departures, state.lane(_W2).departures) == (3, 2)
    assert least.worker == _W3


def test_fewest_departures_outranks_a_lower_index() -> None:
    state = _pool(workers=3)
    _depart_on(state, _W1, 1)
    _depart_on(state, _W3, 1)

    assert _reserved(state.offer(_offer(_ALICE))).worker == _W2


def test_equally_loaded_lanes_go_to_the_lowest_index() -> None:
    state = _pool(workers=3)
    for worker in (_W1, _W2, _W3):
        _depart_on(state, worker, 2)

    assert _reserved(state.offer(_offer(_ALICE))).worker == _W1


def test_no_count_of_departures_refuses_an_offer() -> None:
    state = _pool(workers=1)
    _depart_on(state, _W1, 3)

    assert _reserved(state.offer(_offer(_ALICE))).worker == _W1


def test_with_no_warm_worker_an_offer_is_told_warming() -> None:
    state = DispatchState(worker_count=2, resume_grace_s=_GRACE_S)

    assert state.offer(_offer(_ALICE)) == Refused(Refusal.WARMING)


def test_a_replaced_worker_takes_nothing_until_its_new_incarnation_is_warm() -> None:
    state = _pool(workers=1)
    state.worker_dead(_W1, _incarnation(_W1))
    assert state.offer(_offer(_ALICE)) == Refused(Refusal.WARMING)

    state.worker_warm(_W1, Incarnation("the-next-one"))

    reserved = _reserved(state.offer(_offer(_ALICE)))
    assert _slot(state, reserved.slot).address.incarnation == "the-next-one"


def test_a_worker_index_outside_the_pool_is_refused() -> None:
    state = _pool(workers=1)

    with pytest.raises(ValueError, match="worker"):
        state.worker_warm(_W2, _incarnation(_W2))


def test_a_new_incarnation_cannot_be_warm_over_one_that_never_died() -> None:
    state = _pool(workers=1)

    with pytest.raises(ValueError, match="worker"):
        state.worker_warm(_W1, Incarnation("the-next-one"))


# T1 (§4), in order.


def test_an_offer_during_shutdown_is_refused_before_anything_else() -> None:
    state = _pool()
    state.shut_down()
    token = OfferOrderingToken(client_id="page", sequence=1)

    assert state.offer(_offer(ordering=token)) == Refused(Refusal.SHUTTING_DOWN)

    fresh = _pool()
    assert fresh.lane(_W1).account is None


def test_a_slot_is_minted_reserved_at_version_zero_with_its_page() -> None:
    state = _pool()
    token = OfferOrderingToken(client_id="page", sequence=3)

    reserved = _reserved(
        state.offer(_offer(_ALICE, _FIRST, ordering=token, shows_ack=True))
    )

    slot = _slot(state, reserved.slot)
    assert (slot.state, slot.v) == (SlotState.RESERVED, 0)
    assert (slot.ordering, slot.shows_ack) == (token, True)
    assert (slot.account, slot.session) == (_ALICE, _FIRST)
    assert state.current_attempt(_ALICE) == reserved.slot
    assert reserved.effects == (
        Negotiate(to=slot.address, supersedes=(), ordering=token, shows_ack=True),
    )


def test_an_older_attempt_from_a_page_is_stale_and_its_equal_is_not() -> None:
    state = _pool()
    page = "page"
    state.offer(_offer(ordering=OfferOrderingToken(client_id=page, sequence=5)))

    older = state.offer(_offer(ordering=OfferOrderingToken(page, sequence=4)))
    equal = state.offer(_offer(ordering=OfferOrderingToken(page, sequence=5)))

    assert older == Refused(Refusal.STALE_ATTEMPT)
    assert isinstance(equal, Reserved)


def test_the_sequence_is_recorded_even_when_no_worker_can_take_the_offer() -> None:
    state = DispatchState(worker_count=1, resume_grace_s=_GRACE_S)

    state.offer(_offer(ordering=OfferOrderingToken("page", sequence=5)))
    state.worker_warm(_W1, _incarnation(_W1))
    older = state.offer(_offer(ordering=OfferOrderingToken("page", sequence=4)))

    assert older == Refused(Refusal.STALE_ATTEMPT)


def test_page_sequences_are_kept_per_account() -> None:
    state = _pool()
    state.offer(_offer(_ALICE, ordering=OfferOrderingToken("page", sequence=5)))

    other = state.offer(_offer(_BOB, ordering=OfferOrderingToken("page", sequence=1)))

    assert isinstance(other, Reserved)


def test_a_conflicting_offer_never_records_its_sequence() -> None:
    state = _pool()
    live = _live(state, _ALICE)
    closed = _pc_id(live.slot)
    state.retired(live.slot, now=0.0)

    conflict = state.offer(
        _offer(pc_id=closed, ordering=OfferOrderingToken("page", sequence=9))
    )
    next_attempt = state.offer(_offer(ordering=OfferOrderingToken("page", sequence=1)))

    assert conflict == Refused(Refusal.PEER_CLOSED)
    assert isinstance(next_attempt, Reserved)


@pytest.mark.parametrize("closing", ["retired", "departing", "retiring", "cancelling"])
def test_an_offer_naming_a_closing_peer_is_refused(closing: str) -> None:
    state = _pool()
    named = _live(state, _ALICE)
    if closing == "retired":
        state.retired(named.slot, now=0.0)
    elif closing == "departing":
        state.departure_started(named.slot, v=5)
    elif closing == "retiring":
        _commit(state, _reserved(state.offer(_offer(_ALICE))).slot)
    else:
        named = _reserved(state.offer(_offer(_ALICE)))
        _answer(state, named.slot)
        state.cancel_attempt(named.slot)

    outcome = state.offer(_offer(_ALICE, pc_id=_pc_id(named.slot)))

    assert outcome == Refused(Refusal.PEER_CLOSED)


def test_an_offer_naming_a_serving_peer_goes_to_its_worker_and_mints_nothing() -> None:
    state = _pool()
    named = _live(state, _ALICE)

    outcome = state.offer(_offer(_ALICE, pc_id=_pc_id(named.slot)))

    assert outcome == NamedPeer(slot=named.slot, worker=named.worker)
    assert state.lane(named.worker).attempts == 0
    assert state.current_attempt(_ALICE) is None


def test_an_offer_naming_a_peer_it_never_knew_is_refused_and_mints_nothing() -> None:
    state = _pool()

    outcome = state.offer(_offer(_ALICE, pc_id=PcId("never-seen")))

    assert outcome == Refused(Refusal.PEER_CLOSED)
    assert state.current_attempt(_ALICE) is None
    assert state.lane(_W1).account is None


def test_an_offer_cannot_name_another_accounts_peer() -> None:
    state = _pool()
    alice = _live(state, _ALICE)

    outcome = state.offer(_offer(_BOB, pc_id=_pc_id(alice.slot)))

    assert outcome == Refused(Refusal.PEER_CLOSED)
    assert state.lane(_W2).account is None


# T2-T5b.


def test_an_answer_installs_the_route_of_the_current_attempt() -> None:
    state = _pool()
    attempt = _reserved(state.offer(_offer(_ALICE)))
    pc_id = _pc_id(attempt.slot)
    assert state.route(_ALICE, pc_id) is None

    effects = state.answered(attempt.slot, pc_id, v=1)

    assert effects == ()
    slot = _slot(state, attempt.slot)
    assert (slot.state, slot.v, slot.pc_id) == (SlotState.PENDING, 1, pc_id)
    assert state.route(_ALICE, pc_id) == Route(
        worker=attempt.worker,
        incarnation=_incarnation(attempt.worker),
        slot=attempt.slot,
    )
    assert state.route(_BOB, pc_id) is None


def test_an_answer_after_its_slot_departed_closes_the_peer_and_stays_departing() -> (
    None
):
    state = _pool()
    superseded = _reserved(state.offer(_offer(_ALICE)))
    state.offer(_offer(_ALICE))
    state.departure_started(superseded.slot, v=1)

    effects = state.answered(superseded.slot, _pc_id(superseded.slot), v=2)

    assert effects == (ClosePeer(_slot(state, superseded.slot).address),)
    assert _slot(state, superseded.slot).state is SlotState.DEPARTING


def test_generations_are_counted_per_account() -> None:
    state = _pool()
    alice_first = _reserved(state.offer(_offer(_ALICE)))
    bob = _reserved(state.offer(_offer(_BOB)))

    first = _grant(state, alice_first.slot)
    other = _grant(state, bob.slot)
    state.cancel_attempt(alice_first.slot)
    alice_second = _reserved(state.offer(_offer(_ALICE)))
    second = _grant(state, alice_second.slot)

    assert (first.g, other.g, second.g) == (1, 1, 2)


def test_a_peer_connecting_late_is_not_promoted() -> None:
    state = _pool()
    superseded = _reserved(state.offer(_offer(_ALICE)))
    _answer(state, superseded.slot)
    state.offer(_offer(_ALICE))

    assert state.peer_connected(superseded.slot, v=2) == ()
    assert _slot(state, superseded.slot).state is SlotState.CANCELLING


def test_a_grant_and_a_commit_carry_the_version_main_last_heard() -> None:
    state = _pool()
    attempt = _reserved(state.offer(_offer(_ALICE)))
    grant = _grant(state, attempt.slot)
    address = _slot(state, attempt.slot).address

    effects = state.built(attempt.slot, g=grant.g, v=3, lease_g=99)

    assert grant == PromoteGrant(to=address, g=1, expect_v=2)
    assert effects == (Commit(to=address, g=1, lease_g=99, expect_v=3),)
    assert _slot(state, attempt.slot).state is SlotState.COMMITTING


def test_the_old_conversation_is_untouched_until_its_replacement_commits() -> None:
    state = _pool()
    old = _live(state, _ALICE, _FIRST)
    replacement = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    grant = _grant(state, replacement.slot)
    state.session_bound(replacement.slot, _FIRST)
    state.built(replacement.slot, g=grant.g, v=3, lease_g=7)

    assert _slot(state, old.slot).state is SlotState.LIVE
    assert state.session_owner(_ALICE, _FIRST) == old.slot

    effects = state.committed(replacement.slot, v=4)

    assert _slot(state, replacement.slot).state is SlotState.LIVE
    assert state.session_owner(_ALICE, _FIRST) == replacement.slot
    assert state.current_attempt(_ALICE) is None
    assert _slot(state, old.slot).state is SlotState.RETIRING
    assert effects == (
        Retire(
            to=_slot(state, old.slot).address,
            cause="same_session",
            replaced_by_pc_id=_pc_id(replacement.slot),
        ),
    )


def test_a_commit_of_another_session_preempts_the_account_across_lanes() -> None:
    state = _pool()
    old = _live(state, _ALICE, _FIRST)
    other = _reserved(state.offer(_offer(_ALICE)))

    effects = _commit(state, other.slot)

    assert (old.worker, other.worker) == (_W1, _W2)
    assert effects == (
        Retire(
            to=_slot(state, old.slot).address,
            cause="preempted",
            replaced_by_pc_id=_pc_id(other.slot),
        ),
    )
    assert state.lane(_W2).committed == 1
    assert state.lane(_W2).attempts == 0


def test_a_commit_replaces_a_soft_left_conversation_too() -> None:
    state = _pool(workers=1)
    old = _live(state, _ALICE)
    state.owner_left_softly(old.slot, v=5)
    assert _slot(state, old.slot).state is SlotState.SOFT_LEFT
    assert state.lane(_W1).committed == 1

    effects = _commit(state, _reserved(state.offer(_offer(_ALICE))).slot)

    assert len(effects) == 1
    assert isinstance(effects[0], Retire)
    assert _slot(state, old.slot).state is SlotState.RETIRING
    assert state.lane(_W1).committed == 1


def test_a_failed_attempt_leaves_the_live_conversation_alone() -> None:
    state = _pool()
    live = _live(state, _ALICE)
    attempt = _reserved(state.offer(_offer(_ALICE)))
    _grant(state, attempt.slot)

    effects = state.cancel_attempt(attempt.slot)
    state.departure_started(attempt.slot, v=5)

    assert effects == (Cancel(_slot(state, attempt.slot).address),)
    assert _slot(state, attempt.slot).state is SlotState.DEPARTING
    assert _slot(state, live.slot).state is SlotState.LIVE
    assert state.current_attempt(_ALICE) is None


def _committing(state: DispatchState, offer: Offer, lease_g: int) -> Reserved:
    """Drive an attempt until its `commit` is outstanding."""
    attempt = _reserved(state.offer(offer))
    grant = _grant(state, attempt.slot)
    assert isinstance(
        state.built(attempt.slot, g=grant.g, v=3, lease_g=lease_g)[0], Commit
    )
    return attempt


def test_a_commit_that_crosses_its_cancel_leaves_the_owner() -> None:
    """R2: no T5b for a slot main is cancelling, and only now can its cancel go."""
    state = _pool()
    owner = _live(state, _ALICE, _FIRST)
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)

    cancelled_while_outstanding = state.cancel_attempt(attempt.slot)
    effects = state.committed(attempt.slot, v=4)

    assert cancelled_while_outstanding == (), "commit is outstanding (I9)"
    assert effects == (Cancel(_slot(state, attempt.slot).address),)
    assert _slot(state, attempt.slot).state is SlotState.CANCELLING
    assert _slot(state, owner.slot).state is SlotState.LIVE
    assert state.session_owner(_ALICE, _FIRST) == owner.slot


def test_a_supersede_in_another_lane_waits_for_the_commit_it_crossed() -> None:
    state = _pool()
    owner = _live(state, _ALICE, _FIRST)
    attempt = _committing(state, _offer(_ALICE), lease_g=9)

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    effects = state.committed(attempt.slot, v=4)

    assert (owner.worker, attempt.worker, resume.worker) == (_W1, _W2, _W1)
    assert len(resume.effects) == 1, "no cancel overtakes the outstanding commit"
    assert effects == (Cancel(_slot(state, attempt.slot).address),)


def test_a_commit_superseded_in_its_own_lane_needs_no_second_cancel() -> None:
    """R12: `supersedes` waits with its `negotiate`, so X's cancel goes in that."""
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)

    newest = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert newest.effects == (), "I9: nothing for this lane until `commit` answers"
    assert (newest.worker, newest.rule) == (attempt.worker, AssignmentRule.SESSION)
    held = _slot(state, newest.slot)
    assert held.state is SlotState.RESERVED
    assert state.current_attempt(_ALICE) == newest.slot
    assert state.lane(attempt.worker).unsent_cancels == 1

    effects = state.committed(attempt.slot, v=4)

    assert effects == (
        Negotiate(
            to=held.address, supersedes=(attempt.slot,), ordering=None, shows_ack=False
        ),
    )
    assert state.lane(attempt.worker).unsent_cancels == 0
    assert state.committed(attempt.slot, v=4) == ()


def test_a_failed_commit_releases_the_negotiate_held_behind_it() -> None:
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    newest = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    g = _slot(state, attempt.slot).g
    assert g is not None

    effects = state.promote_failed(attempt.slot, g=g)

    assert effects == (
        Negotiate(
            to=_slot(state, newest.slot).address,
            supersedes=(attempt.slot,),
            ordering=None,
            shows_ack=False,
        ),
    )


def test_a_newer_offer_replaces_a_held_negotiate_with_no_ipc() -> None:
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    replaced = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    newest = _reserved(state.offer(_offer(_ALICE)))
    effects = state.committed(attempt.slot, v=4)

    assert newest.effects == ()
    assert newest.replaced_held == replaced.slot, "its offer needs an answer"
    assert state.slot(replaced.slot) is None
    assert state.current_attempt(_ALICE) == newest.slot
    assert state.lane(attempt.worker).attempts == 1
    assert effects == (
        Negotiate(
            to=_slot(state, newest.slot).address,
            supersedes=(attempt.slot,),
            ordering=None,
            shows_ack=False,
        ),
    )


def test_a_newer_offer_for_another_lane_owes_the_commit_only_its_cancel() -> None:
    state = _pool()
    elsewhere = _live(state, _ALICE, _SECOND)
    attempt = _committing(state, _offer(_ALICE), lease_g=9)
    replaced = _reserved(state.offer(_offer(_ALICE)))

    resume = _reserved(state.offer(_offer(_ALICE, _SECOND)))
    effects = state.committed(attempt.slot, v=4)

    assert (elsewhere.worker, attempt.worker, resume.worker) == (_W1, _W2, _W1)
    assert resume.replaced_held == replaced.slot
    negotiate = resume.effects[-1]
    assert isinstance(negotiate, Negotiate)
    assert negotiate.supersedes == ()
    assert len(resume.effects) == 1
    assert effects == (Cancel(_slot(state, attempt.slot).address),)


def test_an_attempt_held_behind_a_commit_is_cancelled_with_no_ipc() -> None:
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    held = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    cancelled = state.cancel_attempt(held.slot)
    effects = state.committed(attempt.slot, v=4)

    assert cancelled == ()
    assert state.slot(held.slot) is None
    assert state.current_attempt(_ALICE) is None
    assert effects == (Cancel(_slot(state, attempt.slot).address),)


def test_a_slot_retired_with_its_commit_outstanding_strands_no_negotiate() -> None:
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    held = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    address = _slot(state, held.slot).address

    effects = state.retired(attempt.slot, now=0.0)

    assert effects == (
        Negotiate(to=address, supersedes=(), ordering=None, shows_ack=False),
    )


def test_a_departing_slot_holds_a_negotiate_until_its_commit_answers() -> None:
    """T5d: the departure does not end the `commit`."""
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    held = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    state.departure_started(attempt.slot, v=4)
    effects = state.committed(attempt.slot, v=5)

    assert effects == (
        Negotiate(
            to=_slot(state, held.slot).address,
            supersedes=(),
            ordering=None,
            shows_ack=False,
        ),
    )


def test_a_dead_worker_ends_a_commit_and_the_negotiate_held_behind_it() -> None:
    state = _pool()
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    held = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    dead = state.worker_dead(attempt.worker, _incarnation(attempt.worker)).slots

    assert {slot.id for slot in dead} == {attempt.slot, held.slot}
    assert state.current_attempt(_ALICE) is None


def test_a_session_bound_after_a_crossed_commit_has_no_owner() -> None:
    state = _pool()
    attempt = _committing(state, _offer(_ALICE), lease_g=9)
    state.cancel_attempt(attempt.slot)
    state.committed(attempt.slot, v=4)

    state.session_bound(attempt.slot, _FIRST)

    assert state.session_owner(_ALICE, _FIRST) is None


def test_a_failed_commit_sends_the_cancel_held_behind_it() -> None:
    """R1: `promote_failed` answers the `commit`, so no `committed` will free it."""
    state = _pool()
    owner = _live(state, _ALICE, _FIRST)
    attempt = _committing(state, _offer(_ALICE, _FIRST), lease_g=9)
    state.cancel_attempt(attempt.slot)
    g = _slot(state, attempt.slot).g
    assert g is not None

    stale = state.promote_failed(attempt.slot, g=g + 1)
    effects = state.promote_failed(attempt.slot, g=g)
    repeat = state.promote_failed(attempt.slot, g=g)

    assert stale == ()
    assert effects == (Cancel(_slot(state, attempt.slot).address),)
    assert repeat == ()
    assert state.session_owner(_ALICE, _FIRST) == owner.slot


def test_a_failed_commit_of_the_current_attempt_is_cancelled_at_once() -> None:
    state = _pool()
    owner = _live(state, _ALICE)
    attempt = _committing(state, _offer(_ALICE), lease_g=9)
    g = _slot(state, attempt.slot).g
    assert g is not None

    effects = state.promote_failed(attempt.slot, g=g)

    assert effects == (Cancel(_slot(state, attempt.slot).address),)
    assert state.current_attempt(_ALICE) is None
    assert _slot(state, owner.slot).state is SlotState.LIVE


def test_a_commit_for_an_attempt_that_never_sent_one_is_ignored() -> None:
    state = _pool()
    attempt = _reserved(state.offer(_offer(_ALICE)))
    state.cancel_attempt(attempt.slot)

    assert state.committed(attempt.slot, v=4) == ()
    assert _slot(state, attempt.slot).cancel is not None


# Routes and terminal states.


def test_a_retired_slot_is_gone_and_its_peer_is_tombstoned() -> None:
    state = _pool()
    live = _live(state, _ALICE, _FIRST)
    pc_id = _pc_id(live.slot)

    state.retired(live.slot, now=0.0)

    assert state.slot(live.slot) is None
    assert state.route(_ALICE, pc_id) is None
    assert state.session_owner(_ALICE, _FIRST) is None
    assert state.lane(live.worker).account is None


def test_a_retired_peer_stays_refused_however_many_retire_after_it() -> None:
    """R15: RETIRED stays absorbing with no bounded record of who retired."""
    state = _pool()
    first = _live(state, _ALICE)
    state.retired(first.slot, now=0.0)

    for _ in range(100):
        state.retired(_live(state, _ALICE).slot, now=0.0)
    attempt = _reserved(state.offer(_offer(_ALICE)))
    outcome = state.offer(_offer(_ALICE, pc_id=_pc_id(first.slot)))

    assert outcome == Refused(Refusal.PEER_CLOSED)
    assert state.current_attempt(_ALICE) == attempt.slot


def test_events_about_a_slot_that_is_gone_change_nothing() -> None:
    state = _pool()
    live = _live(state, _ALICE)
    state.retired(live.slot, now=0.0)

    assert state.answered(live.slot, _pc_id(live.slot), v=9) == ()
    assert state.peer_connected(live.slot, v=9) == ()
    assert state.built(live.slot, g=1, v=9, lease_g=7) == ()
    assert state.committed(live.slot, v=9) == ()
    assert state.promote_failed(live.slot, g=1) == ()
    assert state.cancel_attempt(live.slot) == ()
    state.departure_started(live.slot, v=9)
    state.owner_left_softly(live.slot, v=9)
    state.session_bound(live.slot, _FIRST)
    state.cancel_sent(live.slot)
    state.retired(live.slot, now=0.0)
    assert state.lane(live.worker).account is None


def test_a_dead_worker_takes_its_slots_routes_and_lane_with_it() -> None:
    state = _pool()
    live = _live(state, _ALICE, _FIRST)
    attempt = _reserved(state.offer(_offer(_ALICE)))
    _answer(state, attempt.slot)
    elsewhere = attempt.worker

    dead = state.worker_dead(live.worker, _incarnation(live.worker)).slots

    assert [(slot.id, slot.state) for slot in dead] == [(live.slot, SlotState.DEAD)]
    assert state.slot(live.slot) is None
    assert state.route(_ALICE, _pc_id(live.slot)) is None
    assert state.session_owner(_ALICE, _FIRST) is None
    assert state.lane(live.worker).account is None
    assert state.current_attempt(_ALICE) == attempt.slot
    assert elsewhere == _W2

    state.worker_dead(elsewhere, _incarnation(elsewhere))

    assert state.current_attempt(_ALICE) is None


def test_a_session_retired_on_a_replaced_worker_has_nowhere_to_return() -> None:
    state = _pool(workers=2)
    blocker = _live(state, _BOB)
    retired = _live(state, _ALICE, _FIRST)
    state.retired(retired.slot, now=0.0)
    state.retired(blocker.slot, now=0.0)
    state.worker_dead(_W2, _incarnation(_W2))
    state.worker_warm(_W2, Incarnation("the-next-one"))

    resume = _reserved(state.offer(_offer(_ALICE, _FIRST, now=1.0)))

    assert retired.worker == _W2
    assert (resume.worker, resume.rule) == (_W1, AssignmentRule.FREE_LANE)


def test_the_death_of_an_incarnation_already_replaced_changes_nothing() -> None:
    state = _pool(workers=1)
    live = _live(state, _ALICE)

    assert state.worker_dead(_W1, Incarnation("an-older-one")).slots == ()
    assert _slot(state, live.slot).state is SlotState.LIVE


# Purity.


def test_the_metadata_is_pure_code(repo_root: Path) -> None:
    """No I/O and no `await`: every call is one critical section (I8)."""
    source = repo_root / "src/therapy/voice/workers/dispatch_state.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        assert not isinstance(
            node, ast.AsyncFunctionDef | ast.Await | ast.AsyncFor | ast.AsyncWith
        ), f"line {node.lineno}"
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)

    print(f"[pure] imported={sorted(imported)}")
    assert imported <= {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "typing",
        "therapy.voice.contracts",
    }


def test_a_retiring_incarnation_takes_no_new_conversation() -> None:
    """R22, rules 3-5. Mutation: assignment ignores retiring -> it lands there -> RED."""
    state = _pool(workers=2)
    state.worker_retiring(_W1, _incarnation(_W1))

    placed = _reserved(state.offer(_offer(_ALICE)))
    state.worker_retiring(_W2, _incarnation(_W2))
    refused = state.offer(_offer(_BOB))

    assert placed.worker == _W2
    assert refused == Refused(Refusal.WARMING)


def test_a_retiring_incarnation_takes_no_resume_and_no_superseding_attempt() -> None:
    """R22, rules 2 and 2b: both name a worker outright, so both must look."""
    state = _pool(workers=2)
    attempt = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    state.worker_retiring(attempt.worker, _incarnation(attempt.worker))

    replacement = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert replacement.worker != attempt.worker
    assert replacement.rule is AssignmentRule.FREE_LANE


def test_a_retiring_incarnation_takes_no_resume_of_a_session_it_serves() -> None:
    """R22, rule 2: past RESERVED, the session's own worker is what names it."""
    state = _pool(workers=2)
    attempt = _reserved(state.offer(_offer(_ALICE, _FIRST)))
    state.answered(attempt.slot, PcId("peer"), 1)
    state.worker_retiring(attempt.worker, _incarnation(attempt.worker))

    replacement = _reserved(state.offer(_offer(_ALICE, _FIRST)))

    assert replacement.worker != attempt.worker


def test_the_next_incarnation_of_a_retired_worker_is_assignable() -> None:
    """Retiring names an incarnation, never a worker's place in the pool."""
    state = _pool(workers=1)
    state.worker_retiring(_W1, _incarnation(_W1))
    state.worker_dead(_W1, _incarnation(_W1))
    state.worker_warm(_W1, Incarnation("the-next-one"))

    assert _reserved(state.offer(_offer(_ALICE))).worker == _W1


def test_a_retiring_incarnation_stays_in_the_lanes_until_it_is_gone() -> None:
    """Readiness and quiescence still have to see what it hosts."""
    state = _pool(workers=1)
    state.worker_retiring(_W1, _incarnation(_W1))

    assert [lane.worker for lane in state.lanes()] == [_W1]
