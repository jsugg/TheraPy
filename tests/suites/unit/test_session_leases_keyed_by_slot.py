"""The session lease, one entry per pipeline start (C2 §6.2).

A start registers an entry that owns nothing; the owner moves only when a start
commits; a start that fails first is abandoned, leaving every other entry as it
was. Each test uses a session of its own: the registry is process-wide.
"""

from __future__ import annotations

import uuid

from therapy.voice import live


def _session() -> str:
    return uuid.uuid4().hex


def test_a_registered_start_takes_nothing_until_it_commits() -> None:
    session_id = _session()
    first = live.claim(session_id, persona="alder")
    second = live.register(session_id, persona="luna")

    standing_aside = live.owns(session_id, first)
    persona_while_starting = live.session_persona(session_id)
    live.commit(session_id, second)

    try:
        assert not standing_aside, "an owner's finalizer ran while a resume started"
        assert persona_while_starting == "alder"
        assert live.owns(session_id, second)
        assert not live.owns(session_id, first)
    finally:
        live.release(session_id, second)
    assert not live.is_active(session_id)


def test_an_abandoned_start_leaves_the_owner_and_its_finalizer_in_place() -> None:
    session_id = _session()
    first = live.claim(session_id)
    second = live.register(session_id)

    kept = live.abandon(session_id, second)

    try:
        assert not kept, "a failed start was kept although the session had an owner"
        assert live.owns(session_id, first)
        assert not live.owns(session_id, second)
    finally:
        live.release(session_id, first)
    assert not live.is_active(session_id)


def test_a_failed_start_nobody_else_holds_is_kept_so_its_session_still_closes() -> None:
    session_id = _session()
    alone = live.register(session_id)
    assert live.is_active(session_id)
    assert live.any_active()

    kept = live.abandon(session_id, alone)

    try:
        assert kept
        assert live.owns(session_id, alone)
    finally:
        live.release(session_id, alone)
    assert not live.is_active(session_id)


def test_a_start_is_abandoned_once_and_a_stale_token_changes_nothing() -> None:
    session_id = _session()
    owner = live.claim(session_id)
    starting = live.register(session_id)
    live.abandon(session_id, starting)

    again = live.abandon(session_id, starting)
    live.commit(session_id, starting)

    try:
        assert not again
        assert live.owns(session_id, owner), "an abandoned start committed later"
    finally:
        live.release(session_id, owner)


def test_without_an_owner_the_newest_start_answers_for_the_session() -> None:
    session_id = _session()
    older = live.register(session_id, persona="alder", allow_materialization=True)
    newer = live.register(session_id, persona="luna", allow_materialization=True)

    lease = live.snapshot(session_id)

    try:
        assert lease is not None
        assert lease.persona == "luna"
        assert lease.materialization_capability is not None
    finally:
        live.release(session_id, older)
        live.release(session_id, newer)
    assert not live.is_active(session_id)
    assert live.snapshot(session_id) is None


def test_persisting_a_lineage_revokes_its_capability_from_every_start_of_it() -> None:
    session_id = _session()
    owner = live.claim(session_id, allow_materialization=True)
    lease = live.snapshot(session_id)
    assert lease is not None
    capability = lease.materialization_capability
    assert live.consume_materialization(session_id, capability)
    resuming = live.register(
        session_id, allow_materialization=True, materialization_parent=capability
    )
    live.release(session_id, owner)

    live.mark_persisted(session_id, owner)
    resumed = live.snapshot(session_id)

    try:
        assert resumed is not None
        assert resumed.materialization_capability is None, (
            "a start of a durable session still offered to create it again"
        )
    finally:
        live.release(session_id, resuming)
