"""The destructive-operation freeze: one holder, and only its token ends it (LD19)."""

from __future__ import annotations

from therapy.server.freeze import DestructiveFreeze, FreezeToken


def test_only_the_token_that_took_the_freeze_ends_it() -> None:
    freeze = DestructiveFreeze()

    token = freeze.acquire()
    refused = freeze.acquire()
    foreign_release = freeze.release(FreezeToken())
    still_held = freeze.held
    assert token is not None
    own_release = freeze.release(token)
    second_release = freeze.release(token)

    assert refused is None, "a second operation took a freeze already held"
    assert (foreign_release, still_held) == (False, True)
    assert (own_release, freeze.held, second_release) == (True, False, False)


def test_a_freeze_ended_by_its_owner_can_be_taken_again_with_a_new_token() -> None:
    freeze = DestructiveFreeze()
    first = freeze.acquire()
    assert first is not None
    assert freeze.release(first)

    second = freeze.acquire()

    assert second is not None
    assert second is not first
    assert not freeze.release(first), "a spent token ended a later freeze"
    assert freeze.held
