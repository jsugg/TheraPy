"""Coming back within the resume window continues a conversation the person did not end.

The page leaves, main closes the conversation after its grace, and the person returns.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.utils.hosted_workers import Rig, hosted_workers, until
from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.memory.store import resume_window_secs

pytestmark = [pytest.mark.integration, pytest.mark.raw_metrics]


@pytest.fixture(autouse=True)
def test_mode_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


def _said_something(store: MemoryStore, words: str = "I walked along the sea") -> str:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", words)
    return session_id


def _closed(store: MemoryStore, session_id: str) -> bool:
    session = store.session(session_id)
    assert session is not None
    return session["ended_at"] is not None


async def _talk_and_leave(rig: Rig, session_id: str, *, sequence: int = 1) -> None:
    """The page goes away, and the server closes the conversation after its grace."""
    await rig.live("page", session=session_id, sequence=sequence)
    await rig.dispatcher.disconnect(None, owner_left=True)
    await until(lambda: _closed(rig.store, session_id), "the server closed it")


def _leave(data_dir: Path, session_id: str, *, times: int = 1) -> None:
    async def scenario() -> None:
        async with hosted_workers(data_dir, grace_s=0.05) as rig:
            for sequence in range(1, times + 1):
                await _talk_and_leave(rig, session_id, sequence=sequence)

    asyncio.run(scenario())


def _end(client: HttpTestClient, store: MemoryStore, session_id: str) -> None:
    assert client.post(f"/api/sessions/{session_id}/finalize").status_code in {200, 202}
    deadline = time.monotonic() + 5
    while not _closed(store, session_id) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _closed(store, session_id)


@pytest.mark.parametrize("times", [1, 2], ids=["left-once", "left-twice"])
def test_a_conversation_the_server_closed_after_the_page_left_is_shown_and_continued(
    data_dir: Path, client: HttpTestClient, times: int
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _leave(data_dir, session_id, times=times)

    back = client.get("/api/resumable", headers={"x-therapy-tail": "1"}).json()

    assert back["session_id"] == session_id, "coming back would start a new conversation"
    assert back["landing"] is not None, "coming back shows an empty start screen"
    assert back["landing"]["session"]["id"] == session_id
    assert [turn["text"] for turn in back["landing"]["turns"]] == ["I walked along the sea"]


def test_closing_after_the_page_left_still_writes_what_the_conversation_left(
    data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _leave(data_dir, session_id)

    session = store.session(session_id)
    assert session is not None
    assert session["summary"] == "The user said: I walked along the sea"
    assert session["recap"] == "You reflected on: I walked along the sea"
    assert store.artifact_states(session_id)["distill"]["status"] == "succeeded"


def test_after_the_window_a_conversation_the_server_closed_stays_closed(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _leave(data_dir, session_id)

    window = resume_window_secs()
    later = datetime.now(UTC) + timedelta(seconds=window + 1)
    assert store.resume_candidate(window, now=later) is None


def test_a_conversation_the_person_ended_is_never_reopened_by_itself(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _end(client, store, session_id)

    back = client.get("/api/resumable", headers={"x-therapy-tail": "1"}).json()

    assert back["session_id"] is None
    assert back["landing"] is None


def test_ending_a_conversation_the_server_had_already_closed_keeps_it_closed(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _leave(data_dir, session_id)
    _end(client, store, session_id)

    back = client.get("/api/resumable", headers={"x-therapy-tail": "1"}).json()

    assert back["session_id"] is None
    assert back["landing"] is None
