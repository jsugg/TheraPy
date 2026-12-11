"""Main returns the turns a stopped run left in progress, as it starts (C2 G13).

Workers open the store without recovery, or each would reset what the others have
in flight, so without this call nothing recovers them: a claim with no expiry is
never released by anything else. A production lifespan with the lane's stand-ins.

Container-only: the lifespan starts real child processes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from therapy.memory import MemoryStore

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]


def test_main_returns_a_stopped_runs_claim_as_it_starts(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    from therapy.server import app as app_mod

    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    store = MemoryStore()
    session_id = store.create_session()
    turn_id = "claimed-by-the-last-run"
    store.accept_voice_intake(session_id, turn_id, b"\x10\x27" * 400, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="last-run")
    assert claim.claim_token is not None
    with store._connect() as connection:  # pyright: ignore[reportPrivateUsage]
        connection.execute("UPDATE voice_intake SET claim_expires_at = NULL, recovery_due = NULL")
        connection.commit()

    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    with TestClient(app_mod.app):
        intake = MemoryStore().voice_intake(turn_id, include_pcm=False)

    assert intake is not None
    print(f"[recovered] state={intake.state} claimed={intake.claim_token}")
    assert (intake.state, intake.claim_token) == ("pending_transcription", None)
