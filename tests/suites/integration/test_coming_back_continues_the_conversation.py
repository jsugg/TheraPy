"""Coming back within the resume window continues a conversation the person did not end.

The page leaves, main closes the conversation after its grace, and the person returns.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi import HTTPException
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import (
    test_accounts_api,
    test_offer_api,
)
from tests.suites.integration import (
    test_voice_turn_pipeline as voice,
)
from tests.suites.integration.test_accounts_api import Accounts
from tests.suites.integration.test_offer_api import FakeVoiceGateway
from tests.utils.hosted_workers import Rig, hosted_workers, state_of, until
from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.memory.store import resume_window_secs
from therapy.server import app as app_module

pytestmark = [pytest.mark.integration, pytest.mark.raw_metrics]

accounts = test_accounts_api.accounts
gateway_client = test_offer_api.gateway_client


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


def _hang_up(data_dir: Path, session_id: str, ended: bool | None) -> None:
    """The page's own hang-up over the route, then the server's closing."""

    async def scenario() -> None:
        async with hosted_workers(data_dir, grace_s=0.05) as rig:
            conversation = await rig.live("page", session=session_id)
            answer = await app_module.disconnect_voice(
                gateway=rig.dispatcher, pc_id=conversation.connection.pc_id, ended=ended
            )
            assert answer == {"disconnected": True}
            await until(lambda: _closed(rig.store, session_id), "the server closed it")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("ended", "comes_back"),
    [(True, False), (None, False), (False, True)],
    ids=["the-person-ends-it", "a-page-from-before-the-update", "switched-away"],
)
def test_a_live_conversation_comes_back_unless_the_person_ended_it(
    data_dir: Path, client: HttpTestClient, ended: bool | None, comes_back: bool
) -> None:
    session_id = _said_something(MemoryStore(data_dir))
    _hang_up(data_dir, session_id, ended)

    back = client.get("/api/resumable", headers={"x-therapy-tail": "1"}).json()

    assert back["session_id"] == (session_id if comes_back else None)
    assert (back["landing"] is not None) is comes_back


def test_a_live_conversation_ended_before_the_server_closed_it_is_not_reopened_meanwhile(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    store.record_ended_by_person(session_id)

    back = client.get("/api/resumable", headers={"x-therapy-tail": "1"}).json()

    assert not _closed(store, session_id)
    assert back["session_id"] is None
    assert back["landing"] is None


def test_ending_a_conversation_whose_peer_is_already_gone_still_ends_it(
    data_dir: Path, client: HttpTestClient, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _leave(data_dir, session_id)

    answer = client.post(
        f"/api/voice/disconnect?pc_id=gone&client_id=page&ended=true&session={session_id}"
    )

    assert answer.status_code == 200
    assert store.resume_candidate(resume_window_secs()) is None


def _refuse_the_write(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: MemoryStore, session_id: str) -> None:
        del self, session_id
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(MemoryStore, "record_ended_by_person", refuse)


def test_ending_says_so_when_it_could_not_be_stored(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _said_something(MemoryStore(data_dir))
    _refuse_the_write(monkeypatch)

    assert client.post(f"/api/sessions/{session_id}/finalize").status_code == 500


def test_ending_a_live_conversation_says_so_and_leaves_it_when_it_could_not_be_stored(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _said_something(MemoryStore(data_dir))
    _refuse_the_write(monkeypatch)

    async def scenario() -> None:
        async with hosted_workers(data_dir, grace_s=0.05) as rig:
            pc_id = (await rig.live("page", session=session_id)).connection.pc_id
            with pytest.raises(HTTPException) as refused:
                await app_module.disconnect_voice(gateway=rig.dispatcher, pc_id=pc_id, ended=True)
            assert refused.value.status_code == 500
            assert state_of(rig, pc_id) == "live"

    asyncio.run(scenario())


def test_a_new_conversation_ends_only_the_one_being_left(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    client, _ = gateway_client
    store = MemoryStore(data_dir)
    earlier = _said_something(store, "Earlier")
    _leave(data_dir, earlier)
    left = _said_something(store, "The one being left")
    _leave(data_dir, left)
    assert store.resume_candidate(resume_window_secs()) == left

    answer = client.post(
        f"/api/offer?new_session=1&left={left}", json={"sdp": "offer-sdp", "type": "offer"}
    )

    assert answer.status_code == 200
    assert store.resume_candidate(resume_window_secs()) == earlier


def test_a_conversation_the_person_ended_and_then_continued_comes_back_again(
    data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _hang_up(data_dir, session_id, True)
    assert store.resume_candidate(resume_window_secs()) is None

    _leave(data_dir, session_id)

    assert store.resume_candidate(resume_window_secs()) == session_id


def test_a_closing_by_a_version_that_keeps_no_record_is_not_undone(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    _leave(data_dir, session_id)
    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        writer.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ?",
            (datetime.now(UTC).isoformat(timespec="microseconds"), session_id),
        )

    assert store.resume_candidate(resume_window_secs()) is None


def test_erasing_everything_forgets_who_closed_what(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    _leave(data_dir, _said_something(service.store))

    service.delete_all()

    with closing(sqlite3.connect(service.store.db_path)) as reader:
        assert reader.execute("SELECT count(*) FROM account_preferences").fetchone() == (0,)


def test_only_recent_closings_are_kept(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    old, recent = _said_something(store), _said_something(store)
    store.record_ended_by_person(old)
    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        two_days_ago = (datetime.now(UTC) - timedelta(days=2)).isoformat(timespec="microseconds")
        writer.execute(
            "UPDATE account_preferences SET value = json_set(value, '$.' || json_quote(?) || '[1]', ?)",
            (old, two_days_ago),
        )
    store.record_ended_by_person(recent)

    with closing(sqlite3.connect(store.db_path)) as reader:
        [value] = reader.execute("SELECT value FROM account_preferences").fetchone()
    assert recent in value
    assert old not in value


def test_a_conversation_comes_back_only_to_its_own_unlocked_account(accounts: Accounts) -> None:
    store = MemoryStore(accounts.member_root)
    session_id = _said_something(store)
    assert store.end_session(session_id, lease_g=store.session_lease(session_id))

    assert accounts.owner.get("/api/resumable").json()["session_id"] is None
    assert accounts.member.get("/api/resumable").json()["session_id"] == session_id

    assert accounts.member.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    assert accounts.member.post("/api/auth/lock").status_code == 200
    locked = accounts.member.get("/api/resumable", headers={"x-therapy-tail": "1"})
    assert (locked.status_code, locked.json()) == (423, {"detail": "locked"})
    accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"})
    assert accounts.member.get("/api/resumable").json()["session_id"] == session_id


def test_the_reply_after_coming_back_knows_what_was_said_before(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    session_id = _said_something(store)
    store.add_turn(session_id, "assistant", "text", "en", "How was the water?")
    _leave(data_dir, session_id)
    requests: list[str] = []

    class RecordingModel(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMContextFrame):
                requests.append(str(frame.context.get_messages()))
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", RecordingModel)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]

    async def deliver(handler: voice._AppMessageHandler, transport: object) -> None:  # pyright: ignore[reportPrivateUsage]
        await handler(transport, {"type": "user_text", "text": "What did I tell you?"}, "test-client")
        assert len(await voice._await_assistant_turns(session_id, 2)) == 2  # pyright: ignore[reportPrivateUsage]

    voice._run_bot_with_delivery(monkeypatch, deliver, new_session=False)  # pyright: ignore[reportPrivateUsage]

    assert requests, "the companion was never asked"
    assert "I walked along the sea" in requests[-1]
    assert "How was the water?" in requests[-1]
    assert [session["id"] for session in store.sessions()] == [session_id]
