"""The owner's hold on the floor lapses on its own, and is moved only by the turn that
holds it; a held reply's chain is bounded."""

from __future__ import annotations

from pipecat.frames.frames import LLMFullResponseEndFrame

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import FloorHoldPark, UserFloorLease


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_an_unrenewed_floor_lapses_after_its_ttl_and_says_so_once() -> None:
    clock = _Clock()
    floor = UserFloorLease(now=clock)
    assert floor.acquire("b", 1)
    clock.now += pipeline.USER_FLOOR_TTL_S - 0.01
    assert floor.active
    assert not floor.lapsed()
    clock.now += 0.02
    assert not floor.active
    assert not floor.holds
    assert floor.lapsed()
    assert not floor.lapsed()


def test_a_renewal_or_a_piece_of_its_recording_keeps_the_floor() -> None:
    clock = _Clock()
    floor = UserFloorLease(now=clock)
    floor.acquire("b", 1)
    clock.now += 4.0
    floor.refresh("b")
    clock.now += 4.0
    assert floor.active
    floor.refresh("other")
    clock.now += 1.5
    assert not floor.active


def test_only_the_turn_that_holds_the_floor_releases_it() -> None:
    clock = _Clock()
    floor = UserFloorLease(now=clock)
    floor.acquire("a", 1)
    floor.acquire("b", 1)
    assert not floor.release("a", 9, "cancelled")
    assert floor.turn_id == "b"
    assert not floor.acquire("b", 0)
    assert not floor.release("b", 0, "cancelled")
    assert floor.release("b", 2, "cancelled")
    assert not floor.holds


def test_an_endpoint_waits_for_its_recording_until_it_is_seen_or_the_handoff_ends() -> None:
    clock = _Clock()
    floor = UserFloorLease(now=clock)
    floor.acquire("b", 1)
    assert floor.release("b", 2, "endpoint")
    assert floor.holds
    assert floor.awaiting_handoff == "b"
    floor.handoff_seen("a")
    assert floor.holds
    floor.handoff_seen("b")
    assert not floor.holds
    floor.acquire("c", 1)
    floor.release("c", 2, "endpoint")
    clock.now += pipeline.USER_FLOOR_HANDOFF_S
    assert not floor.holds


def test_an_endpoint_after_its_recording_is_in_waits_for_nothing() -> None:
    floor = UserFloorLease(now=_Clock())
    floor.acquire("b", 0)
    floor.handoff_seen("b")
    assert floor.active
    assert floor.release("b", None, "endpoint")
    assert not floor.holds
    floor.acquire("c", 0)
    floor.release("c", None, "endpoint")
    assert floor.awaiting_handoff == "c"


def test_let_go_frees_the_floor_and_any_handoff() -> None:
    floor = UserFloorLease(now=_Clock())
    floor.acquire("b", 1)
    floor.release("b", 2, "endpoint")
    floor.acquire("c", 1)
    floor.let_go()
    assert not floor.holds


def _staged() -> pipeline._StagedReply:  # pyright: ignore[reportPrivateUsage]
    return pipeline._StagedReply(None, "words", LLMFullResponseEndFrame())  # pyright: ignore[reportPrivateUsage]


def test_a_held_reply_keeps_its_words_until_the_owner_goes_on() -> None:
    park = FloorHoldPark(now=_Clock())
    held = park.hold(1, _staged())
    assert held.staged is not None
    park.go_on()
    assert held.staged is None
    assert park.continuing
    assert park.hold(1, _staged()).staged is None
    assert park.take() is held
    assert not park.continuing
    assert park.held is None


def test_going_on_with_nothing_held_holds_nothing_back() -> None:
    park = FloorHoldPark(now=_Clock())
    park.go_on()
    assert not park.continuing
    assert park.hold(1, _staged()).staged is not None


def test_a_chain_holds_a_bounded_number_of_replies_for_a_bounded_time() -> None:
    clock = _Clock()
    park = FloorHoldPark(now=clock)
    for generation in range(1, pipeline.FLOOR_HOLD_CHAIN_CAP_PIECES + 1):
        assert park.may_hold(generation)
        park.hold(generation)
        park.take()
    assert not park.may_hold(99)
    park.chain_ended()
    assert park.may_hold(99)
    park.hold(99)
    clock.now += pipeline.FLOOR_HOLD_CHAIN_CAP_S
    assert park.chain_expired()
    assert park.may_hold(99)
    assert not park.may_hold(100)


def test_live_manual_renewals_outlast_the_chain_but_not_the_recording_limit() -> None:
    clock = _Clock()
    floor = UserFloorLease(now=clock)
    park = FloorHoldPark(now=clock, user_floor=floor)
    park.hold(1)
    for seq in range(300):
        assert floor.acquire("b", seq, manual=True)
        clock.now += 2
        if seq < 299:
            assert floor.holds
            assert not park.chain_expired()
    assert floor.lapsed()
    assert not floor.acquire("b", 300, manual=True)
    assert park.chain_expired()
    assert floor.acquire("c", 1, manual=True)
    clock.now += pipeline.USER_FLOOR_TTL_S
    assert floor.lapsed()
    assert park.chain_expired()


def test_hands_free_reacquisition_preserves_the_original_chain_cap() -> None:
    clock = _Clock()
    floor = UserFloorLease(now=clock)
    park = FloorHoldPark(now=clock, user_floor=floor)
    park.hold(1)
    clock.now += pipeline.FLOOR_HOLD_CHAIN_CAP_S - 1
    assert floor.acquire("manual", 1, manual=True)
    assert floor.release("manual", 2, "endpoint")
    assert floor.acquire("hands_free", 1)
    clock.now += 1
    assert park.chain_expired()
    assert floor.release("hands_free", 2, "endpoint")
    assert park.chain_expired()
