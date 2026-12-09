"""Work this boot accepted is swept even while it waits behind an earlier boot's (C3).

Main resumes unfinished work from earlier boots without a returning page.
The intake scheduler takes recordings in session order: post-boot U2 waits
behind unfinished U1, even if U1 was accepted before this boot.

Real `MemoryStore`. **Observation window (G-17):** the store's one answer after the
arrangement. Reddening value: A missing from the sweep's page while
`session_owes_voice_work(A)` names U1, as at `8d42c90`.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from therapy.memory import MemoryStore

_PCM: Final = b"\x10\x27\xf0\xd8" * 800
_PAGE: Final = 64


def _accepted(store: MemoryStore, session_id: str) -> str:
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    return turn_id


def _created_at(store: MemoryStore, turn_id: str) -> str:
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    return intake.created_at


def test_work_this_boot_accepted_behind_an_earlier_boots_is_swept(
    tmp_path: Path,
) -> None:
    """A: U1 before main's boot, unfinished; U2 after it, behind U1. B: an earlier
    boot's work only, also swept. C: U1 before the boot under a living
    claim, U2 after it behind U1: nothing a claimer could take up now."""
    store = MemoryStore(tmp_path)
    a, b, c = store.create_session(), store.create_session(), store.create_session()
    a_first = _accepted(store, a)
    _accepted(store, b)
    c_first = _accepted(store, c)
    [held] = store.claim_pending_voice_intakes(c, claimant="living-conversation")
    assert held.client_turn_id == c_first
    booted = datetime.now(UTC)
    a_second = _accepted(store, a)
    _accepted(store, c)
    since = booted.isoformat(timespec="microseconds")
    assert _created_at(store, a_first) < since <= _created_at(store, a_second), (
        "precondition: U1 accepted before the boot and U2 after it"
    )
    swept = store.sessions_owing_voice_work(booted, None, _PAGE)
    owed = store.session_owes_voice_work(a)
    print(f"[behind an earlier boot] swept={sorted(swept)} a={a} owed={sorted(owed)}")
    assert owed == frozenset({a_first}), f"A owes U1 first: {owed}"
    assert a in swept, "A, holding work this boot accepted, was never swept"
    assert b in swept, "an earlier boot's work must not wait for the page"
    assert c not in swept, "nothing in C is claimable now: its U1 is a living claim's"
