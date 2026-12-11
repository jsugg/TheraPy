"""Reaped-child, committed release and successor claim are different evidence."""

from functools import partial

import pytest

from tests.suites.e2e.carrier_guards import (
    check_worker_death_order,
    death_released_turn,
    successor_claimed_turn,
    worker_kill_observed,
)

_VICTIM = {"index": 1, "pid": 47, "incarnation": "before"}
_EXIT = {
    **_VICTIM, "event.name": "worker.process_exited",
    "operation": "reap", "outcome": "killed",
}
_RELEASE = {
    "event.name": "voice.recovery", "operation": "death_release",
    "outcome": "released", "pc_id": "former", "turn_ids": "another,target",
}
_CLAIM = {
    "event.name": "voice.intake_claimed", "operation": "dispatch", "outcome": "claimed",
    "pc_id": "next", "incarnation": "after", "session_id": "target-session", "turn_ids": "target",
}


def test_carrier_matches_the_exact_kill_release_and_successor_owner() -> None:
    """A sent signal, ordinary release, or a model start cannot satisfy the trace."""
    assert worker_kill_observed(_EXIT, victim=_VICTIM)
    assert not worker_kill_observed({**_EXIT, "operation": "signal"}, victim=_VICTIM)
    assert not worker_kill_observed({**_EXIT, "incarnation": "after"}, victim=_VICTIM)
    assert not worker_kill_observed({**_EXIT, "outcome": "exited"}, victim=_VICTIM)
    assert death_released_turn(_RELEASE, peer="former", turn="target")
    assert not death_released_turn({**_RELEASE, "operation": "release"}, peer="former", turn="target")
    assert not death_released_turn(_RELEASE, peer="former", turn="tar")
    claimed = partial(
        successor_claimed_turn, session="target-session", turn="target", previous_peer="former", victim=_VICTIM,
    )
    assert claimed(_CLAIM)
    assert not claimed({**_CLAIM, "pc_id": "former"})
    assert not claimed({**_CLAIM, "incarnation": "before"})
    assert not claimed({**_CLAIM, "event.name": "llm.attempt_started"})


@pytest.mark.parametrize(
    ("exited", "released", "claimed", "message"),
    [
        (2, 1, 3, "released U before"),
        (1, 3, 2, "claimed U before"),
    ],
)
def test_carrier_rejects_the_wrong_append_order(
    exited: int, released: int, claimed: int, message: str,
) -> None:
    """Do not let later matching records launder an early release or claim."""
    check_worker_death_order(exited=1, released=2, claimed=3)
    with pytest.raises(AssertionError, match=message):
        check_worker_death_order(exited=exited, released=released, claimed=claimed)
