import asyncio
import logging
import time
from pathlib import Path

import pytest

from tests.utils.hosted_session import hosted_session
from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.memory.finalizer import reconnect_grace_secs, register_session_finalizer


@pytest.fixture
def test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


@pytest.mark.parametrize("raw", ["invalid", "nan", "-1", "31"])
def test_reconnect_grace_rejects_invalid_environment_values(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", raw)
    with caplog.at_level(logging.WARNING, logger="therapy.memory.finalizer"):
        assert reconnect_grace_secs() == 5.0
    assert "using 5 seconds" in caplog.text


def test_reconnect_grace_accepts_bounded_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "1.25")
    assert reconnect_grace_secs() == 1.25


def test_background_finalizer_failure_logs_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        async def fail() -> None:
            raise RuntimeError("test finalizer failure")

        task = register_session_finalizer("failure-session", object(), fail())
        with pytest.raises(RuntimeError, match="test finalizer failure"):
            await task
        await asyncio.sleep(0)

    with caplog.at_level(logging.ERROR, logger="therapy.memory.finalizer"):
        asyncio.run(scenario())

    record = next(
        item for item in caplog.records if item.message == "Session finalizer failed"
    )
    assert record.exc_info is not None


@pytest.mark.usefixtures("test_mode")
def test_finalize_session_runs_full_background_finalizer(
    data_dir: Path,
    client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I felt steady today.")

    accepted = client.post(f"/api/sessions/{session_id}/finalize")

    assert accepted.status_code == 202
    assert accepted.json() == {"session_id": session_id, "status": "finalizing"}
    deadline = time.monotonic() + 5
    session = next(item for item in store.sessions() if item["id"] == session_id)
    while session["ended_at"] is None and time.monotonic() < deadline:
        time.sleep(0.02)
        session = next(item for item in store.sessions() if item["id"] == session_id)

    assert session["ended_at"] is not None
    assert store.has_session(session_id), (
        "finalizing must never delete the conversation"
    )
    assert session["summary"] == "The user said: I felt steady today."
    assert session["title"] == "Acceptance conversation"
    assert session["recap"] == "You reflected on: I felt steady today."
    repeated = client.post(f"/api/sessions/{session_id}/finalize")
    assert repeated.status_code == 200
    assert repeated.json() == {"session_id": session_id, "status": "finalized"}


def test_finalize_session_rejects_unknown_or_live_session(
    data_dir: Path, client: HttpTestClient
) -> None:
    assert client.post("/api/sessions/unknown/finalize").status_code == 404

    store = MemoryStore(data_dir)
    session_id = store.create_session()
    with hosted_session(session_id):
        response = client.post(f"/api/sessions/{session_id}/finalize")
        assert response.status_code == 409
        assert response.json() == {"detail": "Session is live — disconnect first"}


@pytest.mark.usefixtures("test_mode")
def test_finalize_discards_draft_without_user_turns(
    data_dir: Path,
    client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "assistant", "text", "en", "Welcome.")

    response = client.post(f"/api/sessions/{session_id}/finalize")

    assert response.status_code == 202
    deadline = time.monotonic() + 5
    while store.has_session(session_id) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not store.has_session(session_id)


def test_atomic_empty_delete_preserves_intake_admitted_after_stale_read(
    data_dir: Path,
) -> None:
    """A durable admission between the old read and delete keeps its session."""
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    stale_turns = store.session_turns(session_id)
    assert not any(turn.get("role") == "user" for turn in stale_turns)

    store.accept_voice_intake(
        session_id,
        "admitted-after-finalizer-read",
        b"\x01\x00" * 16,
        16_000,
    )

    delete_if_empty = getattr(store, "delete_session_if_empty", store.delete_session)
    assert delete_if_empty(session_id) is False, (
        "the stale empty-session decision deleted a newly admitted intake"
    )
    assert store.has_session(session_id)
    assert store.voice_intake("admitted-after-finalizer-read") is not None


def test_sessions_list_adds_bounded_last_message_preview(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Earlier message.")
    last_message = "x" * 300
    store.add_turn(session_id, "assistant", "text", "en", last_message)

    sessions = client.get("/api/sessions").json()["sessions"]
    session = next(item for item in sessions if item["id"] == session_id)

    assert session["preview"] == last_message[:240]
