"""Every accepted, unanswered turn has exactly one owner (C2 §5.5, invariant I3, R34).

Pure code, as main's metadata is. Each story drives `DispatchState` with what a page
and its workers would cause, one step at a time, and checks I3 after every step, over
what main knows:

- a turn main has heard of (`intake_dispatched`) is `OWNED` by one slot, and that slot
  is not terminal (`turn_owner`);
- one main has not heard of yet is still covered by the slot still admitting it,
  whose own `owes()` holds it;
- once its owner ends unanswered, a turn is the store's: main wakes the session's live
  conversation to claim it, once the ended peer's claims are back in the store (§5.5
  move-on); with none, it is durable for C3. Ownership moves only from a holder that
  ended.

With T12 retired (R34) a return never takes a turn from a live owner: the stories are
a return beside a turn's owner, that owner landing it or ending, and its worker dying.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from therapy.voice.contracts import OfferOrderingToken, PageRef
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Commit,
    DispatchState,
    Effect,
    Incarnation,
    Offer,
    PcId,
    PromoteGrant,
    Reserved,
    Retire,
    SessionId,
    Slot,
    SlotId,
    SlotState,
    TurnStanding,
    WakeIntake,
    WorkerIndex,
)

pytestmark = pytest.mark.unit

_ALICE = AccountId("alice")
_SESSION = SessionId("the-session")
_PAGE = "the-page"
_U = "turn-u"


def _pc(slot: SlotId) -> PcId:
    return PcId(f"pc-{slot}")


@dataclass
class _Story:
    """One sequence of steps over a three-worker pool, with I3 checked after each."""

    state: DispatchState = field(
        default_factory=lambda: DispatchState(worker_count=3, resume_grace_s=5.0)
    )
    #: Turns accepted and still unanswered, as the story has it.
    owed: set[str] = field(default_factory=set[str])
    #: Of those, each one main has not heard of, by the slot still admitting it.
    admitting: dict[str, SlotId] = field(default_factory=dict[str, SlotId])
    #: Each step's name and the effects it caused, for a red that reads on its own.
    trail: list[tuple[str, tuple[Effect, ...]]] = field(
        default_factory=list[tuple[str, tuple[Effect, ...]]]
    )

    def __post_init__(self) -> None:
        for index in (1, 2, 3):
            self.state.worker_warm(
                WorkerIndex(index), Incarnation(f"incarnation-{index}")
            )

    def step(self, name: str, effects: tuple[Effect, ...] = ()) -> tuple[Effect, ...]:
        """After any transition: I3 is checked, and the step joins the trail."""
        self.trail.append((name, effects))
        self._check(name)
        return effects

    def slot(self, slot_id: SlotId) -> Slot:
        found = self.state.slot(slot_id)
        assert found is not None, f"slot {slot_id} is over: {self.trail}"
        return found

    def _check(self, name: str) -> None:
        state = self.state
        for turn in sorted(self.owed):
            owner = state.turn_owner(_ALICE, turn)
            if owner is not None:
                assert state.slot(owner.slot) is not None, (
                    f"[{name}] {turn} is {owner} of a slot that is over: {self.trail}"
                )
                continue
            admitter = state.slot(self.admitting.get(turn, SlotId(0)))
            assert admitter is not None, (
                f"[{name}] {turn} is owned by nobody: {self.trail}"
            )

    # What a page and its workers do.

    def offered(self, sequence: int) -> SlotId:
        outcome = self.state.offer(
            Offer(
                account=_ALICE,
                session=_SESSION,
                pc_id=None,
                ordering=OfferOrderingToken(_PAGE, sequence),
                shows_ack=True,
                now=0.0,
            )
        )
        assert isinstance(outcome, Reserved), outcome
        return outcome.slot

    def committing(self, slot: SlotId) -> None:
        self.state.answered(slot, _pc(slot), v=1)
        (grant,) = self.state.peer_connected(slot, v=2)
        assert isinstance(grant, PromoteGrant)
        (commit,) = self.state.built(slot, g=grant.g, v=3, lease_g=7)
        assert isinstance(commit, Commit)

    def live(self, sequence: int) -> SlotId:
        slot = self.offered(sequence)
        self.committing(slot)
        self.step(f"{slot} live", self.state.committed(slot, v=4))
        assert self.slot(slot).state is SlotState.LIVE
        return slot

    def returned(self, sequence: int) -> tuple[SlotId, tuple[Effect, ...]]:
        back = self.offered(sequence)
        self.committing(back)
        return back, self.step(f"{back} committed", self.state.committed(back, v=4))

    def dispatched(self, slot: SlotId, turn: str = _U) -> None:
        self.owed.add(turn)
        self.admitting.pop(turn, None)
        self.state.intake_dispatched(slot, (turn,))
        self.step(f"{slot} dispatched {turn}")

    def accepted_unseen(self, slot: SlotId, turn: str = _U) -> None:
        """Accepted where main has not heard of it: still being admitted there."""
        self.owed.add(turn)
        self.admitting[turn] = slot

    def left(self, sequence: int, pc_id: PcId | None) -> tuple[Effect, ...]:
        left = self.state.owner_left(
            _ALICE, page=PageRef(_PAGE, sequence), pc_id=pc_id, named_turn_ids=(_U,)
        )
        return self.step(f"page left at {sequence}", left.effects)

    def answered(self, slot: SlotId, turn: str = _U) -> None:
        self.state.turns_answered(slot, (turn,))
        self.owed.discard(turn)
        self.admitting.pop(turn, None)
        self.step(f"{slot} answered {turn}")


def _owned(story: _Story, turn: str = _U) -> tuple[TurnStanding, SlotId] | None:
    owner = story.state.turn_owner(_ALICE, turn)
    return None if owner is None else (owner.standing, owner.slot)


def test_a_return_leaves_the_turn_with_its_owner_all_the_way_to_its_answer() -> None:
    """R34: A owns U; the page hides and returns on B. B's commit retires A and takes
    nothing: U stays OWNED by A while A departs, and A's own landing ends it.
    Reddening value: a commit effect other than A's retire (T12's `ReleaseTurns` at
    `ae1acd1`), or U owned by anyone but A before its answer."""
    story = _Story()
    a = story.live(1)
    story.dispatched(a)
    story.left(1, _pc(a))

    b, effects = story.returned(2)
    assert effects == (
        Retire(
            to=story.slot(a).address,
            cause="same_session",
            replaced_by_pc_id=_pc(b),
        ),
    ), story.trail
    assert _owned(story) == (TurnStanding.OWNED, a)

    story.state.departure_started(a, v=6)
    story.step("A departing")
    assert _owned(story) == (TurnStanding.OWNED, a)
    story.answered(a)
    assert story.state.turn_owner(_ALICE, _U) is None


def test_a_departing_conversation_owns_a_turn_it_dispatches_after_a_return() -> None:
    """A was still admitting U when the page returned on B: A's own dispatch, as it
    departs, makes U OWNED by A, never by B. Reddening value: U owned by nobody, or
    by B."""
    story = _Story()
    a = story.live(1)
    story.accepted_unseen(a)
    story.left(1, _pc(a))
    story.state.departure_started(a, v=6)
    story.step("A departing")
    story.returned(2)

    story.dispatched(a)
    assert _owned(story) == (TurnStanding.OWNED, a)


def test_an_owner_that_ends_unanswered_moves_its_turn_on_to_the_live_conversation() -> (
    None
):
    """§5.5 move-on (Sol `4d7a1fa` #1): A owns U and ends without answering it, with B,
    of the same session, live. U leaves main's table for the store, and A's end is one
    `WakeIntake` for B, which releases A's claims first, so B's scheduler claims U now.
    Reddening value: `()` (as at `4d7a1fa`: U only deleted), U still owned by A, or a
    wake for anyone but B."""
    story = _Story()
    a = story.live(1)
    story.dispatched(a)
    story.left(1, _pc(a))
    b, _ = story.returned(2)

    story.owed.discard(_U)  # the store's now, claimed by whoever is woken for it
    effects = story.step("A over", story.state.retired(a, now=1.0))

    assert story.state.turn_owner(_ALICE, _U) is None
    assert effects == (
        WakeIntake(story.slot(b).address, turn_ids=(_U,), release_first=_pc(a)),
    ), story.trail
    assert story.slot(b).state is SlotState.LIVE


def test_an_owner_that_ends_with_no_live_conversation_leaves_its_turn_to_the_store() -> (
    None
):
    """§5.5 with no live slot of the session: A owns U and its page never returns, so
    A's end wakes nobody, and U is the store's, durable for C3. Reddening value: a
    wake, or U still owned by A."""
    story = _Story()
    a = story.live(1)
    story.dispatched(a)
    story.left(1, _pc(a))
    story.state.departure_started(a, v=6)
    story.step("A departing")

    story.owed.discard(_U)  # the store's, for C3
    effects = story.step("A over", story.state.retired(a, now=1.0))

    assert story.state.turn_owner(_ALICE, _U) is None
    assert effects == (), effects


def test_a_worker_dying_mid_reply_moves_its_turn_on_to_the_live_conversation() -> None:
    """T14 and §5.5: A, owning U, is in a worker that takes no new conversation, so the
    return B is placed in another; then A's worker dies. U leaves main's table, no
    slot owns it, and the death is one `WakeIntake` for B, after A's claims are
    released. Reddening value: no wake (as at `4d7a1fa`), or U owned by a dead slot."""
    story = _Story()
    a = story.live(1)
    story.dispatched(a)
    story.left(1, _pc(a))
    story.state.worker_retiring(story.slot(a).worker, story.slot(a).incarnation)
    b, _ = story.returned(2)
    assert story.slot(b).worker != story.slot(a).worker

    story.owed.discard(_U)  # the store's now, claimed by whoever is woken for it
    died = story.state.worker_dead(story.slot(a).worker, story.slot(a).incarnation)
    story.step("A's worker died", died.effects)

    assert [slot.id for slot in died.slots] == [a]
    assert story.state.turn_owner(_ALICE, _U) is None
    assert died.effects == (
        WakeIntake(story.slot(b).address, turn_ids=(_U,), release_first=_pc(a)),
    ), story.trail
    assert story.slot(b).state is SlotState.LIVE


def test_a_return_owns_and_settles_what_it_dispatches_itself() -> None:
    """The return's own turn is its own: B dispatches V, OWNED by B, and B's landing
    ends it, while A still owns U. Reddening value: V owned by anyone but B, or U
    moved."""
    story = _Story()
    a = story.live(1)
    story.dispatched(a)
    story.left(1, _pc(a))
    b, _ = story.returned(2)

    story.dispatched(b, "turn-v")
    assert _owned(story, "turn-v") == (TurnStanding.OWNED, b)
    assert _owned(story) == (TurnStanding.OWNED, a)
    story.answered(b, "turn-v")
    assert story.state.turn_owner(_ALICE, "turn-v") is None
    assert _owned(story) == (TurnStanding.OWNED, a)
