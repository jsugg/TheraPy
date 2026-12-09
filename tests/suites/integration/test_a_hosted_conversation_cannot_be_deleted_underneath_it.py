"""Main's liveness checks see a conversation that runs in a worker (LD15, §6.5, R20).

Main's `live` is empty for a hosted conversation, so a check reading it passes one
that is running: its session deleted or finalized underneath it. Through the real
routes, over the real dispatcher and worker hosts, while a worker holds it LIVE and
again while it holds only a DEPARTING slot. And once the slot has gone, while main's
schedule has its closing: armed, or running in a worker (§6.5's "finalizing").

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import pytest

from tests.utils.hosted_workers import (
    Conversation,
    Rig,
    hosted_workers,
    state_of,
    until,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.server import app as app_mod
from therapy.voice.fence import DEFAULT_ACCOUNT_ID

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_pipecat,
    pytest.mark.raw_metrics,
]

_LIVE, _DEPARTING = "live", "departing"
_IN_GRACE, _FINALIZING = "in_grace", "finalizing"
#: Far past a catch-up with nothing to do: it is held, not slow, if it takes this.
_WITHIN_S = 5.0
#: Past anything a test waits for: the timer stays armed for it to look at.
_LONG_GRACE_S = 60.0
_REFUSED_LIVE = {"detail": "Session is live — disconnect first"}
_DELETE_EVERYTHING = {"confirmation": "DELETE EVERYTHING"}


def _forget_data_services() -> None:
    """The app's cached services are pinned to whichever directory built them."""
    for name in ("_store", "_model", "_research", "_insights", "_data"):
        getattr(app_mod, name).cache_clear()


@pytest.fixture(autouse=True)
def fresh_data_services(data_dir: Path) -> Iterator[None]:
    """The app's handlers with no lifespan, so what it would build first is built here."""
    del data_dir  # the fixture's isolation is its effect
    _forget_data_services()
    app_mod._model()  # pyright: ignore[reportPrivateUsage]
    yield
    _forget_data_services()


@dataclass(eq=False, slots=True)
class _Hosted:
    rig: Rig
    conversation: Conversation
    session_id: str
    http: httpx.AsyncClient

    @property
    def store(self) -> MemoryStore:
        return self.rig.store


def _a_stored_session(store: MemoryStore) -> str:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "i had a long day")
    return session_id


def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_mod.app), base_url="http://therapy"
    )


@asynccontextmanager
async def _hosted(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    held_as: str,
    *,
    grace_s: float = 5.0,
) -> AsyncGenerator[_Hosted, None]:
    """A stored session a worker holds as `held_as`, with main's gateway its dispatcher."""
    async with hosted_workers(data_dir, grace_s=grace_s) as rig:
        monkeypatch.setattr(app_mod, "_voice_gateway", rig.dispatcher)
        session_id = _a_stored_session(rig.store)
        conversation = await rig.live("a", session=session_id)
        in_flight = asyncio.Event()
        if held_as == _DEPARTING:
            conversation.in_flight = in_flight
            await rig.dispatcher.disconnect(None, owner_left=True)
            pc_id = conversation.connection.pc_id
            await until(lambda: state_of(rig, pc_id) == _DEPARTING, "A departing")
        async with _http() as http:
            try:
                yield _Hosted(rig, conversation, session_id, http)
            finally:
                in_flight.set()


@pytest.mark.parametrize("held_as", [_LIVE, _DEPARTING])
def test_deleting_a_session_a_worker_holds_is_refused(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, held_as: str
) -> None:
    """Mutation: `delete_session` reads `live` again -> 200, row gone -> RED."""

    async def run() -> None:
        async with _hosted(data_dir, monkeypatch, held_as) as hosted:
            response = await hosted.http.delete(f"/api/sessions/{hosted.session_id}")
            assert response.status_code == 409
            assert response.json() == _REFUSED_LIVE
            assert hosted.store.has_session(hosted.session_id)

    asyncio.run(run())


@pytest.mark.parametrize("held_as", [_LIVE, _DEPARTING])
def test_finalizing_a_session_a_worker_holds_is_refused(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, held_as: str
) -> None:
    """Mutation: manual finalize reads `live` again -> 202 -> RED."""

    async def run() -> None:
        async with _hosted(data_dir, monkeypatch, held_as) as hosted:
            response = await hosted.http.post(
                f"/api/sessions/{hosted.session_id}/finalize"
            )
            assert response.status_code == 409
            assert response.json() == _REFUSED_LIVE

    asyncio.run(run())


@pytest.mark.parametrize("held_as", [_LIVE, _DEPARTING])
def test_restore_and_delete_all_are_refused_while_a_worker_holds_a_conversation(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, held_as: str
) -> None:
    """LD13. Mutation: `_voice_is_in_use` ignores the lanes -> 200 -> RED."""
    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "0")

    async def run() -> None:
        async with _hosted(data_dir, monkeypatch, held_as) as hosted:
            exported = await hosted.http.get("/api/data/export")
            assert exported.status_code == 200, exported.text
            restored = await hosted.http.post(
                "/api/data/restore",
                files={"file": ("snapshot.json", exported.content, "application/json")},
            )
            deleted = await hosted.http.request(
                "DELETE", "/api/data", json=_DELETE_EVERYTHING
            )
            assert (restored.status_code, deleted.status_code) == (409, 409)
            assert hosted.store.has_session(hosted.session_id)

    asyncio.run(run())


def _no_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], asyncio.Event]:
    """Finalization reduced to who reached it, held until the event is set."""
    reached: list[str] = []
    released = asyncio.Event()

    async def held(session_id: str, **_: object) -> None:
        reached.append(session_id)
        await released.wait()

    monkeypatch.setattr(finalizer, "_finalize_data", held)
    return reached, released


@pytest.mark.parametrize("held_as", [_LIVE, _DEPARTING])
def test_startup_catch_up_skips_a_session_a_worker_holds(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, held_as: str
) -> None:
    """Mutation: catch-up reads `live` again, or the app does not pass the check -> it
    finalizes a running conversation -> RED."""
    reached, released = _no_finalization(monkeypatch)
    released.set()

    async def run() -> None:
        async with _hosted(data_dir, monkeypatch, held_as):
            await app_mod._catch_up_on_finalization()  # pyright: ignore[reportPrivateUsage]
            assert reached == []

    asyncio.run(run())


def test_a_session_whose_conversation_has_ended_can_be_deleted(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check is the slot's life and its closing's, no longer. Mutation: always
    refuse -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def run() -> None:
        async with _hosted(data_dir, monkeypatch, _LIVE, grace_s=0.01) as hosted:
            pc_id = hosted.conversation.connection.pc_id
            assert await hosted.rig.dispatcher.disconnect(pc_id)
            await until(lambda: state_of(hosted.rig, pc_id) is None, "A retired")
            await until(lambda: not _on_mains_schedule(hosted), "A's session closed")
            response = await hosted.http.delete(f"/api/sessions/{hosted.session_id}")
            assert response.status_code == 200, response.text

    asyncio.run(run())


def _on_mains_schedule(hosted: _Hosted) -> bool:
    return hosted.rig.dispatcher.closes_session(DEFAULT_ACCOUNT_ID, hosted.session_id)


@dataclass(eq=False, slots=True)
class _HeldPass:
    """A worker's one pass of finalization, reduced to who reached it."""

    reached: list[str]
    released: asyncio.Event


def _held_pass(monkeypatch: pytest.MonkeyPatch) -> _HeldPass:
    held = _HeldPass([], asyncio.Event())

    async def one_pass(session_id: str, **_: object) -> bool:
        held.reached.append(session_id)
        await held.released.wait()
        return False

    monkeypatch.setattr(finalizer, "_finalize_under_one_lease", one_pass)
    return held


@asynccontextmanager
async def _closing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, state: str, held: _HeldPass
) -> AsyncGenerator[_Hosted, None]:
    """A stored session with no slot, on main's schedule: armed, or running in a worker."""
    grace_s = _LONG_GRACE_S if state == _IN_GRACE else 0.01
    async with _hosted(data_dir, monkeypatch, _LIVE, grace_s=grace_s) as hosted:
        pc_id = hosted.conversation.connection.pc_id
        assert await hosted.rig.dispatcher.disconnect(pc_id)
        await until(lambda: state_of(hosted.rig, pc_id) is None, "A retired")
        assert _on_mains_schedule(hosted), "the slot went and took the closing with it"
        if state == _FINALIZING:
            await until(lambda: bool(held.reached), "a worker began finalizing")
        try:
            yield hosted
        finally:
            held.released.set()


@pytest.mark.parametrize("state", [_IN_GRACE, _FINALIZING])
def test_deleting_a_session_main_is_closing_is_refused(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Brief: main could not see a worker's finalizer once the last slot ended.
    Mutation: `_session_is_in_use` drops the schedule -> 200, row gone -> RED."""
    held = _held_pass(monkeypatch)

    async def run() -> None:
        async with _closing(data_dir, monkeypatch, state, held) as hosted:
            response = await hosted.http.delete(f"/api/sessions/{hosted.session_id}")
            assert response.status_code == 409, response.text
            assert response.json() == _REFUSED_LIVE
            assert hosted.store.has_session(hosted.session_id)

    asyncio.run(run())


@pytest.mark.parametrize("state", [_IN_GRACE, _FINALIZING])
def test_restore_and_delete_all_are_refused_while_main_is_closing_a_session(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """LD13, freeze (a). Mutation: `_voice_is_in_use` drops the schedule -> a
    worker's finalizer writes across the restore -> RED."""
    held = _held_pass(monkeypatch)

    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "0")

    async def run() -> None:
        async with _closing(data_dir, monkeypatch, state, held) as hosted:
            exported = await hosted.http.get("/api/data/export")
            assert exported.status_code == 200, exported.text
            restored = await hosted.http.post(
                "/api/data/restore",
                files={"file": ("snapshot.json", exported.content, "application/json")},
            )
            deleted = await hosted.http.request(
                "DELETE", "/api/data", json=_DELETE_EVERYTHING
            )
            assert (restored.status_code, deleted.status_code) == (409, 409)
            assert hosted.store.has_session(hosted.session_id)
            assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run())


@pytest.mark.parametrize("state", [_IN_GRACE, _FINALIZING])
def test_manual_finalize_of_a_session_main_is_closing_adds_nothing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Today's answer for a session in its grace. Mutation: it ignores the schedule ->
    a second finalizer of one row, in main, beside the worker's -> RED."""
    held = _held_pass(monkeypatch)

    async def run() -> None:
        async with _closing(data_dir, monkeypatch, state, held) as hosted:
            already = list(held.reached)
            response = await hosted.http.post(
                f"/api/sessions/{hosted.session_id}/finalize"
            )
            assert response.status_code == 202, response.text
            assert response.json()["status"] == "finalizing"
            if state == _IN_GRACE:
                assert not finalizer.session_finalizing(hosted.session_id)
            assert held.reached == already

    asyncio.run(run())


@pytest.mark.parametrize("state", [_IN_GRACE, _FINALIZING])
def test_startup_catch_up_skips_a_session_main_is_closing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Mutation: the app does not pass the schedule -> two finalizers of one row -> RED."""
    held = _held_pass(monkeypatch)

    async def run() -> None:
        async with _closing(data_dir, monkeypatch, state, held):
            already = list(held.reached)
            finished = await asyncio.wait_for(
                app_mod._catch_up_on_finalization(),  # pyright: ignore[reportPrivateUsage]
                _WITHIN_S,
            )
            assert (finished, held.reached) == ([], already)

    asyncio.run(run())


def _refused_codes(responses: tuple[httpx.Response, ...]) -> list[int]:
    return [response.status_code for response in responses]


async def _destructive_requests(
    http: httpx.AsyncClient, session_id: str
) -> tuple[httpx.Response, ...]:
    return (
        await http.delete(f"/api/sessions/{session_id}"),
        await http.request("DELETE", "/api/data", json=_DELETE_EVERYTHING),
    )


def test_a_session_main_is_finalizing_refuses_both_deletes(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.5's "finalizing": main's own schedule, never `live`. Mutation: the guards
    stop reading the schedule -> the row goes under the finalizer -> RED."""
    reached, released = _no_finalization(monkeypatch)
    store = MemoryStore(data_dir)
    session_id = _a_stored_session(store)

    async def run() -> None:
        async with _http() as http:
            accepted = await http.post(f"/api/sessions/{session_id}/finalize")
            assert accepted.status_code == 202, accepted.text
            await until(lambda: reached == [session_id], "the finalizer began")
            try:
                refused = await _destructive_requests(http, session_id)
            finally:
                released.set()
            assert _refused_codes(refused) == [409, 409]
            await finalizer.drain_session_finalizers(5.0)

    asyncio.run(run())
    assert store.has_session(session_id)


def test_a_session_catch_up_is_finalizing_refuses_both_deletes(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catch-up runs one session at a time, with no task of its own in the schedule.
    Mutation: it stops marking the session -> the row goes under it -> RED."""
    reached, released = _no_finalization(monkeypatch)
    store = MemoryStore(data_dir)
    session_id = _a_stored_session(store)

    async def run() -> None:
        catching_up = asyncio.create_task(
            finalizer.finish_what_the_last_run_left(
                store, user_model=UserModel(data_dir)
            )
        )
        await until(lambda: reached == [session_id], "catch-up began")
        async with _http() as http:
            try:
                refused = await _destructive_requests(http, session_id)
            finally:
                released.set()
        assert await catching_up == [session_id]
        assert _refused_codes(refused) == [409, 409]

    asyncio.run(run())
    assert store.has_session(session_id)


def test_a_refused_delete_leaves_no_freeze_behind(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LD19: an offer after a refused delete-all is not told `warming`."""

    async def run() -> None:
        async with _hosted(data_dir, monkeypatch, _LIVE) as hosted:
            refused = await hosted.http.request(
                "DELETE", "/api/data", json=_DELETE_EVERYTHING
            )
            assert refused.status_code == 409
            detail = cast("dict[str, object]", json.loads(refused.text))["detail"]
            assert detail == "Disconnect live conversations before data restore/delete"
            assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run())
