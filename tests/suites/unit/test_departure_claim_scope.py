"""A detached pipeline claims only the work it owned or was explicitly given."""

from dataclasses import replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pytest

from therapy import write_fence
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import CONNECT_TIMEOUT_S, MemoryStore, VoiceReplyRecovery
from therapy.voice.departure import DepartureClaim, DepartureWork, VoiceGeneration
from therapy.voice.recovery_policy import voice_commit_wait_s


class _Connection:
    pass


def test_departure_cannot_claim_unrelated_new_work_but_can_take_a_named_turn(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = uuid4().hex
    pcm = b"\x10\x00"
    connection = _Connection()

    def claim() -> list[str]:
        with pipeline.departure_work(connection).claiming():
            rows = store.claim_pending_voice_intakes(session, claimant="departing")
        return [row.client_turn_id for row in rows]

    pipeline.freeze_departure_work(connection)
    store.accept_voice_intake(session, "U2", pcm, 16_000)
    assert claim() == [], "U2 arrived after the departure was frozen"
    pending = store.voice_intake("U2")
    assert pending is not None
    assert (pending.pcm, pending.attempts) == (pcm, 0)
    pipeline.freeze_departure_work(connection, ("U2",))
    assert claim() == ["U2"]


@pytest.mark.parametrize("freeze_before", [True, False], ids=["before-reserve", "after-reserve"])
def test_freeze_resolves_the_race_with_the_transaction_before_it_spends_an_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, freeze_before: bool,
) -> None:
    from collections.abc import Collection

    store = MemoryStore(tmp_path)
    session = uuid4().hex
    pcm = b"\x10\x00"
    connection = _Connection()
    store.accept_voice_intake(session, "speech", pcm, 16_000)
    reserve = DepartureClaim.reserve

    def overlap(attempt: DepartureClaim, turns: Collection[str]) -> bool:
        if freeze_before:
            pipeline.freeze_departure_work(connection)
        selected = reserve(attempt, turns)
        if not freeze_before:
            pipeline.freeze_departure_work(connection)
        return selected

    monkeypatch.setattr(DepartureClaim, "reserve", overlap)
    with pipeline.departure_work(connection).claiming():
        claims = store.claim_pending_voice_intakes(session, claimant="departing")
    assert [row.client_turn_id for row in claims] == ([] if freeze_before else ["speech"])
    row = store.voice_intake("speech")
    assert row is not None
    assert row.attempts == int(not freeze_before)
    assert pipeline.departure_work(connection).allowed() == (set() if freeze_before else {"speech"})


@pytest.mark.parametrize("stage", ["recognition", "voice"])
def test_departure_constrains_recognition_recovery_and_committed_voice(
    tmp_path: Path, stage: str,
) -> None:
    store = MemoryStore(tmp_path)
    session = uuid4().hex
    pcm = b"\x10\x00"
    connection = _Connection()
    store.accept_voice_intake(session, "speech", pcm, 16_000)
    [original] = store.claim_pending_voice_intakes(session, claimant="initial")
    token = original.claim_token
    assert token is not None
    store.add_turn_once(
        session, "user", "voice", "en", "heard", client_turn_id="speech",
        voice_intake_claim=token,
    )
    if stage == "voice":
        store.commit_voice_reply(session, ["speech"], {"speech": token}, "voice", "en", "reply")
    assert store.release_voice_intake_claims("initial") == 1

    pipeline.freeze_departure_work(connection)
    scope = pipeline.departure_work(connection)
    with scope.claiming():
        if stage == "recognition":
            assert store.claim_recognized_voice_intakes(session, claimant="departing") == []
        else:
            assert store.claim_pending_voice_replies(session, claimant="departing") == []

    pipeline.freeze_departure_work(connection, ("speech",))
    with scope.claiming():
        if stage == "recognition":
            [recognized] = store.claim_recognized_voice_intakes(session, claimant="departing")
            assert recognized.client_turn_id == "speech"
        else:
            [reply] = store.claim_pending_voice_replies(session, claimant="departing")
            assert reply.client_turn_ids == ("speech",)


@pytest.mark.parametrize("case", ["timely", "wrong-token", "wrong-attempt", "expired-store-wait", "expired-lease", "named-later"])
def test_departure_promotes_only_its_exact_timely_reservation(
    case: Literal["timely", "wrong-token", "wrong-attempt", "expired-store-wait", "expired-lease", "named-later"],
) -> None:
    scope = DepartureWork()
    generation = VoiceGeneration(2, "retry:token", 1, ("speech",))
    predecessor = "1:healthy"
    scope.voice_handed_on(predecessor)
    if case == "named-later":
        scope.freeze((), ("speech",))
    settle_s = voice_commit_wait_s(CONNECT_TIMEOUT_S)
    # Wall time is controlled independently of the real local reservation clock.
    wall_now = 0.0
    with scope.claiming() as attempt:
        assert attempt.reserve_voice(generation, lease_until=settle_s)
        scope.freeze((), ())
        assert scope.frozen_voice_order() == (predecessor,)
        attempt.commit_voice(generation)
        reserved_at = attempt.reserved_at
        assert reserved_at is not None
        returned = generation
        if case == "wrong-token":
            returned = replace(generation, claim="retry:another")
        if case == "wrong-attempt":
            returned = replace(generation, attempts=generation.attempts + 1)
        registered = scope.register_voice(
            attempt, returned,
            now=reserved_at + settle_s if case == "expired-store-wait" else reserved_at,
            wall_now=settle_s if case == "expired-lease" else wall_now, settle_s=settle_s,
        )
        assert registered == (case in {"timely", "named-later"}), f"wrong registration authority for {case}"
        if registered:
            assert not scope.register_voice(attempt, returned, now=reserved_at, wall_now=wall_now, settle_s=settle_s)
    scope.voice_handed_on(returned.execution_id, healthy_predecessors={predecessor})
    expected = (predecessor, returned.execution_id) if case == "timely" else (predecessor,)
    assert scope.frozen_voice_order() == expected, f"ineligible reservation inherited predecessor credit: {case}"


def _seed_unvoiced_reply(store: MemoryStore) -> tuple[str, int]:
    session = uuid4().hex
    store.accept_voice_intake(session, "speech", b"\x10\x00", 16_000)
    [claim] = store.claim_pending_voice_intakes(session, claimant="seed")
    assert claim.claim_token is not None
    store.add_turn_once(session, "user", "voice", "en", "heard", client_turn_id="speech", voice_intake_claim=claim.claim_token)
    reply = store.commit_voice_reply(session, ["speech"], {"speech": claim.claim_token}, "voice", "en", "reply")
    assert store.release_voice_intake_claims("seed") == 1
    return session, reply.turn_id


def test_failed_sqlite_commit_cannot_promote_its_reservation_or_a_named_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    session, reply = _seed_unvoiced_reply(store)
    scope = DepartureWork()
    predecessor = "first:healthy"
    scope.voice_handed_on(predecessor)
    captured: list[VoiceGeneration] = []

    def fail(connection: write_fence.FencedConnection) -> None:
        row = connection.execute(
            "SELECT claim_token, synthesis_attempts FROM voice_intake WHERE client_turn_id = 'speech'"
        ).fetchone()
        assert row is not None
        assert isinstance(row[0], str)
        assert isinstance(row[1], int)
        captured.append(VoiceGeneration(reply, row[0], row[1], ("speech",)))
        scope.freeze((), ())
        raise OSError("injected claim commit failure")

    settle_s = voice_commit_wait_s(CONNECT_TIMEOUT_S)
    with scope.claiming() as attempt:
        with monkeypatch.context() as injected:
            injected.setattr(write_fence.FencedConnection, "commit", fail)
            with pytest.raises(OSError, match="injected claim commit failure"):
                store.claim_pending_voice_replies(session, claimant="failed")
        [candidate] = captured
        reserved_at = attempt.reserved_at
        assert reserved_at is not None
        assert not scope.register_voice(attempt, candidate, now=reserved_at, wall_now=0, settle_s=settle_s), (
            "rolled-back claim was promoted before SQLite committed"
        )
    row = store.voice_intake("speech")
    assert row is not None
    assert (row.claim_token, row.synthesis_attempts) == (None, 0)
    scope.freeze((), ("speech",))
    with scope.claiming() as replacement:
        [successor] = store.claim_pending_voice_replies(session, claimant="successor")
        assert successor.claim_token != candidate.claim
        reserved_at = replacement.reserved_at
        assert reserved_at is not None
        assert scope.register_voice(replacement, successor.generation, now=reserved_at, wall_now=0, settle_s=settle_s)
    scope.voice_handed_on(successor.generation.execution_id, healthy_predecessors={predecessor})
    assert scope.frozen_voice_order() == (predecessor,), "a named successor inherited a rolled-back generation"


@pytest.mark.parametrize("change", ["same", "released", "replacement", "missing-member"])
def test_dispatch_rechecks_current_claim_and_the_actual_bound_set(
    tmp_path: Path, change: Literal["same", "released", "replacement", "missing-member"],
) -> None:
    store = MemoryStore(tmp_path)
    session, _ = _seed_unvoiced_reply(store)
    [original] = store.claim_pending_voice_replies(session, claimant="original")
    recovery: VoiceReplyRecovery = original
    if change in {"released", "replacement"}:
        assert store.release_voice_intake_claims("original") == 1
    if change == "replacement":
        [new] = store.claim_pending_voice_replies(session, claimant="replacement")
        assert store.voice_reply_claim_is_current(new)
    if change == "missing-member":
        recovery = replace(original, client_turn_ids=())
    assert store.voice_reply_claim_is_current(recovery) == (change == "same"), f"incorrect durable dispatch authority: {change}"
