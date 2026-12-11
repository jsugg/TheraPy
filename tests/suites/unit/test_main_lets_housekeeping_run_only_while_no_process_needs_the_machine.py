"""Main's arbitration of the one machine, as pure code (C2 §6.6, LD22, I14).

The pure items of S7h's test. Nothing here runs a worker or waits: each test
feeds the table what a worker would report, with the time passed in, and reads
what main should send as data. `_W1` and `_W2` are two workers' incarnations, and
`MAIN` is main itself, which runs housekeeping too (preflight list 2, row 8).
"""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

import pytest

from therapy.voice.workers.arbitration import (
    MAIN,
    AdmissionGrant,
    ArbitrationBounds,
    ArbitrationEffect,
    ArbitrationKey,
    ArbitrationState,
    ArbitrationTable,
    HoldId,
    JobId,
    RestoredForeground,
)
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    SessionId,
    SlotId,
)
from therapy.voice.workers.protocol import CATALOGUE

_ALICE = AccountId("alice")
_BOB = AccountId("bob")
_FIRST = SessionId("first-session")
_SECOND = SessionId("second-session")
_W1 = Incarnation("incarnation-of-1")
_W2 = Incarnation("incarnation-of-2")
_HOLD = HoldId("hold-1")
_JOB = JobId("job-1")
_OTHER_JOB = JobId("job-2")
_THIRD_JOB = JobId("job-3")
_FLOOR = "presence"
_TTL_MS = 30_000
_T = 1_000.0
_BOUNDS = ArbitrationBounds(
    connecting_s=45.0,
    settle_s=30.0,
    quiet_s=90.0,
    wait_s=300.0,
    queue_s=200.0,
)
_NO_ONE = ArbitrationState(owner_waiting=False, foreground_holds=(), generation=0)


def _key(
    slot: int = 1,
    incarnation: Incarnation = _W1,
    *,
    account: AccountId = _ALICE,
    session: SessionId | None = _FIRST,
    generation: int | None = 1,
) -> ArbitrationKey:
    return ArbitrationKey(
        account=account,
        session=session,
        slot=SlotId(slot),
        generation=generation,
        incarnation=incarnation,
    )


_A = _key(1, _W1)
_B = _key(2, _W2)


def _table() -> ArbitrationTable:
    return ArbitrationTable(_BOUNDS)


def _hold(
    table: ArbitrationTable,
    key: ArbitrationKey = _B,
    hold: HoldId = _HOLD,
    *,
    at: float = _T,
    ttl_ms: int = _TTL_MS,
) -> tuple[ArbitrationEffect, ...]:
    return table.hold_acquired(key, hold, kind=_FLOOR, ttl_ms=ttl_ms, now=at)


def _ask(
    table: ArbitrationTable,
    job: JobId = _JOB,
    by: ArbitrationKey | None = _A,
    *,
    at: float = _T,
) -> tuple[ArbitrationEffect, ...]:
    return table.admission_requested(job, "summarize", by=by, now=at)


def _grants(effects: tuple[ArbitrationEffect, ...]) -> tuple[AdmissionGrant, ...]:
    return tuple(effect for effect in effects if isinstance(effect, AdmissionGrant))


def _broadcasts(effects: tuple[ArbitrationEffect, ...]) -> tuple[ArbitrationState, ...]:
    return tuple(effect for effect in effects if isinstance(effect, ArbitrationState))


# A foreground hold, in any process, keeps housekeeping waiting.


def test_a_hold_in_another_worker_keeps_a_workers_job_waiting_until_released() -> None:
    table = _table()
    _hold(table, _B)

    assert _ask(table, _JOB, by=_A) == ()

    released = table.hold_released(_B, _HOLD, now=_T + 1)
    assert _grants(released) == (AdmissionGrant(_JOB, to=_A),)


def test_a_hold_in_a_worker_keeps_mains_own_job_waiting_until_released() -> None:
    table = _table()
    _hold(table, _B)

    assert _ask(table, _JOB, by=MAIN) == ()

    released = table.hold_released(_B, _HOLD, now=_T + 1)
    assert _grants(released) == (AdmissionGrant(_JOB, to=MAIN),)


def test_a_hold_in_the_same_worker_keeps_its_job_waiting_too() -> None:
    table = _table()
    _hold(table, _A)

    assert _ask(table, _JOB, by=_A) == ()
    assert _grants(table.hold_released(_A, _HOLD, now=_T + 1)) == (
        AdmissionGrant(_JOB, to=_A),
    )


def test_a_hold_of_another_account_still_holds_the_one_machine() -> None:
    table = _table()
    alices = _key(1, _W1, account=_ALICE)
    bobs = _key(2, _W2, account=_BOB)
    _hold(table, bobs)

    assert _ask(table, _JOB, by=alices) == ()
    assert _grants(table.hold_released(bobs, _HOLD, now=_T + 1)) == (
        AdmissionGrant(_JOB, to=alices),
    )


def test_a_job_is_granted_at_once_when_nothing_holds_the_machine() -> None:
    assert _grants(_ask(_table(), _JOB, by=_A)) == (AdmissionGrant(_JOB, to=_A),)


def test_killing_a_worker_releases_its_holds_and_lets_the_job_through() -> None:
    table = _table()
    _hold(table, _B)
    _ask(table, _JOB, by=_A)

    effects = table.incarnation_dead(_W2, now=_T + 1)

    assert _broadcasts(effects)[0].foreground_holds == ()
    assert _grants(effects) == (AdmissionGrant(_JOB, to=_A),)


def test_a_dead_workers_holds_are_its_own_and_no_one_elses() -> None:
    table = _table()
    _hold(table, _A, HoldId("alive"))
    _hold(table, _B, HoldId("dying"))
    _ask(table, _JOB, by=MAIN)

    effects = table.incarnation_dead(_W2, now=_T + 1)

    assert table.state.foreground_holds == ("alive",)
    assert _grants(effects) == ()


def test_a_ttl_expiry_releases_an_orphan_hold_and_not_a_moment_sooner() -> None:
    table = _table()
    _hold(table, _B, ttl_ms=_TTL_MS)
    _ask(table, _JOB, by=_A)

    assert table.time_passed(_T + 29.999) == ()

    expired = table.time_passed(_T + 30.0)
    assert _broadcasts(expired)[0].foreground_holds == ()
    assert _grants(expired) == (AdmissionGrant(_JOB, to=_A),)


def test_acquiring_a_hold_again_renews_its_ttl() -> None:
    table = _table()
    _hold(table, _B, at=_T)
    _hold(table, _B, at=_T + 20)

    assert table.time_passed(_T + 30.0) == ()
    assert table.state.foreground_holds == (_HOLD,)


def test_the_same_hold_id_in_two_slots_is_two_holds() -> None:
    table = _table()
    _hold(table, _A)
    _hold(table, _B)

    table.hold_released(_A, _HOLD, now=_T + 1)

    assert table.state.foreground_holds == (_HOLD,)


def test_a_slot_cannot_release_another_slots_hold() -> None:
    table = _table()
    _hold(table, _B)

    assert table.hold_released(_A, _HOLD, now=_T + 1) == ()
    assert table.state.foreground_holds == (_HOLD,)


def test_a_replayed_release_changes_nothing() -> None:
    table = _table()
    _hold(table, _B)

    assert _broadcasts(table.hold_released(_B, _HOLD, now=_T + 1))
    assert table.hold_released(_B, _HOLD, now=_T + 2) == ()


# `arbitration_state` and `admission_grant`.


def test_the_effects_carry_exactly_what_their_messages_carry() -> None:
    state_fields = {field.name for field in fields(ArbitrationState)}

    assert state_fields == set(CATALOGUE["arbitration_state"].body.required)
    assert "job_id" in {field.name for field in fields(AdmissionGrant)}
    assert set(CATALOGUE["admission_grant"].body.required) == {"job_id"}


def test_the_table_starts_with_no_one_waiting() -> None:
    assert _table().state == _NO_ONE


def test_a_hold_is_broadcast_as_a_foreground_hold_alone() -> None:
    table = _table()

    assert _hold(table, _B) == (
        ArbitrationState(owner_waiting=False, foreground_holds=(_HOLD,), generation=1),
    )


def test_a_turn_owed_is_broadcast_as_the_owner_waiting_alone() -> None:
    table = _table()

    assert table.spoke(_A, "turn-1", now=_T) == (
        ArbitrationState(owner_waiting=True, foreground_holds=(), generation=1),
    )


def test_a_connection_coming_up_is_broadcast_as_the_owner_waiting() -> None:
    table = _table()

    assert table.connecting(_key(session=None, generation=None), now=_T) == (
        ArbitrationState(owner_waiting=True, foreground_holds=(), generation=1),
    )


def test_foreground_holds_are_listed_in_a_stable_order() -> None:
    table = _table()
    _hold(table, _B, HoldId("b"))
    _hold(table, _A, HoldId("a"))

    assert table.state.foreground_holds == ("a", "b")


def test_what_changes_nothing_is_not_broadcast() -> None:
    table = _table()
    table.spoke(_A, "turn-1", now=_T)
    before = table.state
    assert before.owner_waiting is True

    assert table.spoke(_A, "turn-2", now=_T + 1) == ()
    assert table.answered(_A, "turn-1", now=_T + 2) == ()
    assert table.time_passed(_T + 3) == ()
    assert table.state == before


def test_the_generation_rises_with_every_kind_of_change_and_only_then() -> None:
    table = _table()
    seen: list[int] = []

    def note(effects: tuple[ArbitrationEffect, ...]) -> None:
        seen.extend(state.generation for state in _broadcasts(effects))

    note(_hold(table, _B, at=_T))
    note(table.hold_released(_B, _HOLD, now=_T + 1))
    note(_hold(table, _B, at=_T + 2, ttl_ms=1_000))
    note(table.time_passed(_T + 3))
    note(_hold(table, _B, HoldId("killed"), at=_T + 4))
    note(table.incarnation_dead(_W2, now=_T + 5))
    note(table.spoke(_A, "turn-1", now=_T + 6))
    note(table.slot_ended(_A.slot, now=_T + 7))

    assert seen == list(range(1, 9))
    assert table.state.generation == 8


def test_the_state_tells_a_fresh_worker_what_it_missed() -> None:
    table = _table()
    broadcast = _broadcasts(_hold(table, _B))

    assert table.state == broadcast[-1]


def test_the_broadcast_comes_before_the_grant_that_it_frees() -> None:
    table = _table()
    _hold(table, _B)
    _ask(table, _JOB, by=_A)

    effects = table.hold_released(_B, _HOLD, now=_T + 1)

    assert [type(effect) for effect in effects] == [ArbitrationState, AdmissionGrant]


# Activity: completion clears only that owner's entries.


def test_a_clear_all_answer_clears_only_its_own_slots_turns() -> None:
    table = _table()
    table.spoke(_A, "mine", now=_T)
    table.spoke(_A, "mine-too", now=_T)
    table.spoke(_B, "theirs", now=_T)

    assert table.answered(_A, None, now=_T + 1) == ()
    assert table.state.owner_waiting is True

    assert _broadcasts(table.answered(_B, None, now=_T + 2))[0].owner_waiting is False


def test_a_named_answer_settles_only_the_turn_it_names() -> None:
    table = _table()
    table.spoke(_A, "first", now=_T)
    table.spoke(_A, "second", now=_T)

    assert table.answered(_A, "first", now=_T + 1) == ()
    assert table.state.owner_waiting is True

    assert _broadcasts(table.answered(_A, "second", now=_T + 2))
    assert table.state.owner_waiting is False


def test_answering_a_turn_twice_is_fine() -> None:
    table = _table()
    table.spoke(_A, "turn-1", now=_T)

    assert _broadcasts(table.answered(_A, "turn-1", now=_T + 1))
    assert table.answered(_A, "turn-1", now=_T + 2) == ()


def test_a_turn_in_one_slot_does_not_clear_another_slots_connection() -> None:
    table = _table()
    table.connecting(_B, now=_T)

    table.spoke(_A, "turn-1", now=_T + 1)
    table.answered(_A, "turn-1", now=_T + 2)

    assert table.state.owner_waiting is True


def test_words_arriving_are_the_proof_that_a_slots_connection_came_up() -> None:
    table = _table()
    table.connecting(_A, now=_T)
    assert table.state.owner_waiting is True

    table.spoke(_A, "turn-1", now=_T + 1)
    table.answered(_A, "turn-1", now=_T + 2)

    assert table.state.owner_waiting is False


def test_being_connected_takes_the_connection_off_the_waiting() -> None:
    table = _table()
    table.connecting(_A, now=_T)

    assert _broadcasts(table.connected(_A, now=_T + 1))[0].owner_waiting is False


def test_a_connection_that_never_comes_up_stops_holding_things_back() -> None:
    table = _table()
    table.connecting(_A, now=_T)
    _ask(table, _JOB, by=MAIN, at=_T)

    assert table.time_passed(_T + 44.999) == ()

    lapsed = table.time_passed(_T + 45.0)
    assert _broadcasts(lapsed)[0].owner_waiting is False
    assert _grants(lapsed) == (AdmissionGrant(_JOB, to=MAIN),)


def test_a_slots_entries_survive_its_session_binding_and_its_promotion() -> None:
    table = _table()
    unbound = _key(1, _W1, session=None, generation=None)
    promoted = _key(1, _W1, session=_SECOND, generation=7)
    table.connecting(unbound, now=_T)
    table.spoke(unbound, "turn-1", now=_T + 1)
    _hold(table, unbound, at=_T + 1)
    assert table.state.owner_waiting is True
    assert table.state.foreground_holds == (_HOLD,)

    table.answered(promoted, "turn-1", now=_T + 2)
    table.hold_released(promoted, _HOLD, now=_T + 2)

    assert table.state.owner_waiting is False
    assert table.state.foreground_holds == ()


def test_a_slot_ending_drops_its_holds_and_activity_and_no_one_elses() -> None:
    table = _table()
    table.spoke(_A, "mine", now=_T)
    _hold(table, _A, HoldId("mine"))
    _hold(table, _B, HoldId("theirs"))

    table.slot_ended(_A.slot, now=_T + 1)

    assert table.state.foreground_holds == ("theirs",)
    assert table.state.owner_waiting is False


def test_a_slot_ending_lets_a_waiting_job_through() -> None:
    table = _table()
    table.spoke(_B, "turn-1", now=_T)
    _ask(table, _JOB, by=_A, at=_T)

    assert _grants(table.slot_ended(_B.slot, now=_T + 1)) == (
        AdmissionGrant(_JOB, to=_A),
    )


# The rest of `my_turn_at_the_machine`, in one place for every process.


def test_a_turn_owed_keeps_a_job_waiting_until_it_is_answered() -> None:
    table = _table()
    table.spoke(_B, "turn-1", now=_T)

    assert _ask(table, _JOB, by=_A, at=_T) == ()
    assert _grants(table.answered(_B, "turn-1", now=_T + 1)) == (
        AdmissionGrant(_JOB, to=_A),
    )


def test_the_machine_is_left_alone_after_a_conversation_ends() -> None:
    table = _table()
    table.conversation_ended(_B, now=_T)

    assert _ask(table, _JOB, by=_A, at=_T + 1) == ()
    assert table.time_passed(_T + 29.999) == ()
    assert _grants(table.time_passed(_T + 30.0)) == (AdmissionGrant(_JOB, to=_A),)


def test_the_settling_outlives_the_slot_that_ended() -> None:
    table = _table()
    table.conversation_ended(_B, now=_T)
    table.slot_ended(_B.slot, now=_T + 1)

    assert _ask(table, _JOB, by=_A, at=_T + 2) == ()
    assert _grants(table.time_passed(_T + 30.0)) == (AdmissionGrant(_JOB, to=_A),)


def test_a_job_waits_for_a_lull_in_an_open_conversation() -> None:
    table = _table()
    table.connected(_B, now=_T)

    assert _ask(table, _JOB, by=_A, at=_T + 1) == ()
    table.spoke(_B, "turn-1", now=_T + 10)
    table.answered(_B, "turn-1", now=_T + 20)

    assert table.time_passed(_T + 109.999) == ()
    assert _grants(table.time_passed(_T + 110.0)) == (AdmissionGrant(_JOB, to=_A),)


def test_an_answer_a_snapshot_reports_keeps_the_quiet_an_answer_seen_keeps() -> None:
    """§6.6 past a gap: B's answer was lost, and the snapshot is the first main hears of
    it. Main cannot know when it landed, so the quiet `answered` would have started runs
    from the restore. RED at HEAD: the restore keeps the clock of B's turn, long past,
    and the job is granted at once. Mutation: restore without the clock -> RED."""
    table = _table()
    table.connected(_B, now=_T)
    table.spoke(_B, "turn-1", now=_T)
    assert _ask(table, _JOB, by=_A, at=_T + 1) == ()

    restored = table.restored(
        (RestoredForeground(key=_B, owed=(), holds={}),), now=_T + 150
    )

    assert _grants(restored) == (), (
        "housekeeping ran in the quiet a restored answer owes"
    )
    assert table.time_passed(_T + 239.999) == ()
    assert _grants(table.time_passed(_T + 240.0)) == (AdmissionGrant(_JOB, to=_A),)


def test_an_ending_closes_only_its_own_conversation() -> None:
    table = _table()
    table.connected(_A, now=_T)
    table.connected(_B, now=_T)
    table.conversation_ended(_A, now=_T + 1)
    _ask(table, _JOB, by=MAIN, at=_T + 2)

    assert table.time_passed(_T + 31.0) == ()
    assert _grants(table.time_passed(_T + 90.0)) == (AdmissionGrant(_JOB, to=MAIN),)


def test_a_slot_ending_closes_its_conversation() -> None:
    table = _table()
    table.connected(_B, now=_T)
    _ask(table, _JOB, by=_A, at=_T + 1)

    assert _grants(table.slot_ended(_B.slot, now=_T + 2)) == (
        AdmissionGrant(_JOB, to=_A),
    )


def test_one_job_runs_at_a_time_across_every_process_in_the_order_asked() -> None:
    table = _table()
    assert _grants(_ask(table, _JOB, by=_A, at=_T)) == (AdmissionGrant(_JOB, to=_A),)
    assert _ask(table, _OTHER_JOB, by=MAIN, at=_T + 1) == ()
    assert _ask(table, _THIRD_JOB, by=_B, at=_T + 2) == ()

    second = table.admission_released(_JOB, by=_A, now=_T + 3)
    assert _grants(second) == (AdmissionGrant(_OTHER_JOB, to=MAIN),)

    third = table.admission_released(_OTHER_JOB, by=MAIN, now=_T + 4)
    assert _grants(third) == (AdmissionGrant(_THIRD_JOB, to=_B),)


def test_mains_own_running_job_keeps_a_workers_job_waiting() -> None:
    table = _table()
    _ask(table, _JOB, by=MAIN, at=_T)

    assert _ask(table, _OTHER_JOB, by=_A, at=_T + 1) == ()
    assert _grants(table.admission_released(_JOB, by=MAIN, now=_T + 2)) == (
        AdmissionGrant(_OTHER_JOB, to=_A),
    )


def test_a_job_asks_again_for_the_foreground_after_queueing() -> None:
    table = _table()
    _ask(table, _JOB, by=_A, at=_T)
    _ask(table, _OTHER_JOB, by=MAIN, at=_T + 1)
    table.spoke(_B, "turn-1", now=_T + 2)

    assert table.admission_released(_JOB, by=_A, now=_T + 3) == ()
    assert _grants(table.answered(_B, "turn-1", now=_T + 4)) == (
        AdmissionGrant(_OTHER_JOB, to=MAIN),
    )


def test_a_turn_that_never_settles_cannot_stop_housekeeping_for_good() -> None:
    table = _table()
    table.spoke(_B, "stuck", now=_T)
    _ask(table, _JOB, by=_A, at=_T)

    assert table.time_passed(_T + 299.999) == ()
    assert _grants(table.time_passed(_T + 300.0)) == (AdmissionGrant(_JOB, to=_A),)


def test_the_wait_for_the_foreground_counts_from_reaching_the_front() -> None:
    table = _table()
    table.spoke(_B, "stuck", now=_T)
    table.admission_requested(_OTHER_JOB, "summarize", by=MAIN, now=_T)
    table.time_passed(_T + 300.0)
    _ask(table, _JOB, by=_A, at=_T + 300.0)

    table.admission_released(_OTHER_JOB, by=MAIN, now=_T + 350.0)

    assert table.time_passed(_T + 649.999) == ()
    assert _grants(table.time_passed(_T + 650.0)) == (AdmissionGrant(_JOB, to=_A),)


def test_a_job_wedged_open_cannot_stop_the_queue_for_good() -> None:
    table = _table()
    _ask(table, _JOB, by=_A, at=_T)
    _ask(table, _OTHER_JOB, by=MAIN, at=_T + 1)

    assert table.time_passed(_T + 200.999) == ()
    assert _grants(table.time_passed(_T + 201.0)) == (
        AdmissionGrant(_OTHER_JOB, to=MAIN),
    )


def test_a_job_given_up_while_queued_never_gets_a_grant() -> None:
    table = _table()
    _hold(table, _B)
    _ask(table, _JOB, by=_A)
    _ask(table, _OTHER_JOB, by=MAIN)

    assert table.admission_released(_JOB, by=_A, now=_T + 1) == ()

    assert _grants(table.hold_released(_B, _HOLD, now=_T + 2)) == (
        AdmissionGrant(_OTHER_JOB, to=MAIN),
    )


def test_a_repeated_request_is_one_job() -> None:
    table = _table()
    _hold(table, _B)
    _ask(table, _JOB, by=_A)
    _ask(table, _JOB, by=_A)

    released = table.hold_released(_B, _HOLD, now=_T + 1)

    assert _grants(released) == (AdmissionGrant(_JOB, to=_A),)
    assert table.admission_released(_JOB, by=_A, now=_T + 2) == ()


def test_a_replayed_release_frees_nothing_the_second_time() -> None:
    table = _table()
    _ask(table, _JOB, by=_A, at=_T)
    table.admission_released(_JOB, by=_A, now=_T + 1)
    _ask(table, _OTHER_JOB, by=MAIN, at=_T + 2)
    _ask(table, _THIRD_JOB, by=_B, at=_T + 3)

    assert table.admission_released(_JOB, by=_A, now=_T + 4) == ()
    assert _grants(table.admission_released(_OTHER_JOB, by=MAIN, now=_T + 5)) == (
        AdmissionGrant(_THIRD_JOB, to=_B),
    )


def test_two_processes_may_use_the_same_job_id() -> None:
    table = _table()
    _ask(table, _JOB, by=_A, at=_T)
    _ask(table, _JOB, by=_B, at=_T + 1)

    assert table.admission_released(_JOB, by=MAIN, now=_T + 2) == ()
    assert _grants(table.admission_released(_JOB, by=_A, now=_T + 3)) == (
        AdmissionGrant(_JOB, to=_B),
    )


def test_a_job_outlives_its_slots_end_because_finalize_start_names_a_retired_slot() -> (
    None
):
    table = _table()
    _ask(table, _JOB, by=_A, at=_T)
    _ask(table, _OTHER_JOB, by=_A, at=_T + 1)
    _ask(table, _THIRD_JOB, by=MAIN, at=_T + 2)

    table.slot_ended(_A.slot, now=_T + 3)

    assert _grants(table.admission_released(_JOB, by=_A, now=_T + 4)) == (
        AdmissionGrant(_OTHER_JOB, to=_A),
    )


def test_a_dead_incarnation_gives_back_its_running_job() -> None:
    table = _table()
    _ask(table, _JOB, by=_B, at=_T)
    _ask(table, _OTHER_JOB, by=_A, at=_T + 1)

    assert _grants(table.incarnation_dead(_W2, now=_T + 2)) == (
        AdmissionGrant(_OTHER_JOB, to=_A),
    )


def test_a_dead_incarnation_gives_up_its_queued_job() -> None:
    table = _table()
    _hold(table, _A)
    _ask(table, _JOB, by=_B, at=_T)
    _ask(table, _OTHER_JOB, by=MAIN, at=_T)

    table.incarnation_dead(_W2, now=_T + 1)

    assert _grants(table.hold_released(_A, _HOLD, now=_T + 2)) == (
        AdmissionGrant(_OTHER_JOB, to=MAIN),
    )


def test_a_dead_incarnation_drops_the_job_of_a_slot_that_retired_first() -> None:
    table = _table()
    _ask(table, _JOB, by=_B, at=_T)
    table.slot_ended(_B.slot, now=_T + 1)

    table.incarnation_dead(_W2, now=_T + 2)

    assert _grants(_ask(table, _OTHER_JOB, by=_A, at=_T + 3)) == (
        AdmissionGrant(_OTHER_JOB, to=_A),
    )


@pytest.mark.parametrize("event", ["hold", "turn", "connecting", "connected", "job"])
def test_a_late_event_from_a_dead_incarnation_brings_nothing_back(event: str) -> None:
    table = _table()
    table.incarnation_dead(_W2, now=_T)

    match event:
        case "hold":
            late = _hold(table, _B, at=_T + 1)
        case "turn":
            late = table.spoke(_B, "turn-1", now=_T + 1)
        case "connecting":
            late = table.connecting(_B, now=_T + 1)
        case "connected":
            late = table.connected(_B, now=_T + 1)
        case _:
            late = _ask(table, _JOB, by=_B, at=_T + 1)

    assert late == ()
    assert table.state == _NO_ONE
    assert _grants(_ask(table, _OTHER_JOB, by=_A, at=_T + 2)) == (
        AdmissionGrant(_OTHER_JOB, to=_A),
    )


# When the dispatcher must look again: time alone changes things.


def test_nothing_pending_needs_no_wake() -> None:
    table = _table()
    table.conversation_ended(_A, now=_T)
    _ask(table, _JOB, by=MAIN, at=_T + 1)
    assert table.next_wake(_T + 1) == _T + 30.0

    table.admission_released(_JOB, by=MAIN, now=_T + 2)

    assert table.next_wake(_T + 2) is None


def test_the_next_wake_is_the_earliest_expiry() -> None:
    table = _table()
    _hold(table, _B, HoldId("long"), at=_T, ttl_ms=20_000)
    _hold(table, _A, HoldId("short"), at=_T, ttl_ms=10_000)

    assert table.next_wake(_T) == _T + 10.0

    table.time_passed(_T + 10.0)
    assert table.next_wake(_T + 10.0) == _T + 20.0


def test_a_connection_coming_up_wakes_at_its_limit() -> None:
    table = _table()
    table.connecting(_A, now=_T)

    assert table.next_wake(_T) == _T + 45.0


def test_a_job_behind_a_running_one_wakes_at_the_queue_bound() -> None:
    table = _table()
    _ask(table, _JOB, by=_A, at=_T)
    _ask(table, _OTHER_JOB, by=MAIN, at=_T + 1)

    assert table.next_wake(_T + 1) == _T + 201.0


def test_a_job_at_the_front_wakes_at_the_wait_bound() -> None:
    table = _table()
    table.spoke(_B, "stuck", now=_T)
    _ask(table, _JOB, by=_A, at=_T)

    assert table.next_wake(_T) == _T + 300.0


def test_a_job_wakes_when_the_dust_settles() -> None:
    table = _table()
    table.conversation_ended(_B, now=_T)
    _ask(table, _JOB, by=_A, at=_T + 1)

    assert table.next_wake(_T + 1) == _T + 30.0


def test_a_job_wakes_when_the_conversation_goes_quiet() -> None:
    table = _table()
    table.connected(_B, now=_T)
    _ask(table, _JOB, by=_A, at=_T + 1)

    assert table.next_wake(_T + 1) == _T + 90.0


def test_a_moment_already_past_is_never_a_wake() -> None:
    table = _table()
    table.conversation_ended(_B, now=_T)
    table.spoke(_B, "stuck", now=_T + 100)
    _ask(table, _JOB, by=_A, at=_T + 100)

    assert table.next_wake(_T + 100) == _T + 400.0


def test_waking_exactly_when_told_is_enough_at_any_float() -> None:
    table = _table()
    start = 12_345.678_9
    _hold(table, _B, at=start, ttl_ms=_TTL_MS)
    _ask(table, _JOB, by=_A, at=start)

    wake = table.next_wake(start)

    assert wake is not None
    assert _grants(table.time_passed(wake)) == (AdmissionGrant(_JOB, to=_A),)


# Purity.


def test_the_table_is_pure_code(repo_root: Path) -> None:
    """No I/O and no `await`: every call is one critical section (I8, R11)."""
    source = repo_root / "src/therapy/voice/workers/arbitration.py"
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
        "dataclasses",
        "typing",
        "therapy.voice.workers.dispatch_state",
    }
