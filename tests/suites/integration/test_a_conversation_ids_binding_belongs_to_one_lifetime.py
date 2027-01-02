"""What main remembers of a conversation id belongs to one lifetime of it.

Main keeps, per id a worker bound, the persona it was opened as and whether it
was stored (`_BoundSession`). An unused id now opens as itself, so the same id
can be bound again after its grace ran out, as a new conversation; and an id
can stop being stored when its conversation is deleted or a restore replaces
the store. None of that may carry the earlier lifetime's persona or its stored
flag into the next one.

The real dispatcher over real hosts (`hosted_workers`), main's clock in the
test's hand, as in the conversation-outlives-its-worker tests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Final

import pytest

from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils.hosted_workers import Rig, hosted_workers, state_of, until
from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.observability import clock as app_clock
from therapy.server import app as app_module
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import AccountId

pytestmark = [pytest.mark.integration]

_GRACE_S: Final = 5.0
_PAST_THE_GRACE_S: Final = _GRACE_S + 3.0

type _Scenario = Callable[[Rig, "_Clock"], Coroutine[object, object, None]]


class _Clock:
    """Main's clock, moved on by the test: everything else keeps real time."""

    def __init__(self) -> None:
        self.offset_s = 0.0

    def __call__(self) -> float:
        return app_clock.now() + self.offset_s


def _run(data_dir: Path, scenario: _Scenario) -> None:
    clock = _Clock()

    async def run() -> None:
        async with hosted_workers(data_dir, grace_s=_GRACE_S, clock=clock) as rig:
            await scenario(rig, clock)

    asyncio.run(run())


async def _bound(rig: Rig, sdp: str, session: str, persona: str | None) -> str:
    answer = await rig.offered(
        sdp, page=f"page-{sdp}", session=session, persona=persona
    )
    worker = rig.hosting(answer.pc_id)
    cast_peer = worker.handler.connections[answer.pc_id].pc
    assert isinstance(cast_peer, FakePeerEmits)
    cast_peer.connect()
    await until(lambda: state_of(rig, answer.pc_id) == "live", f"{sdp} went live")
    await rig.caught_up()
    return answer.pc_id


async def _ended(rig: Rig, pc_id: str) -> None:
    assert await rig.dispatcher.disconnect(pc_id)
    await until(lambda: state_of(rig, pc_id) is None, "its slot ended")
    await rig.caught_up()


def _personas(rig: Rig) -> dict[str, str | None]:
    return rig.dispatcher._ephemeral_personas(AccountId(DEFAULT_ACCOUNT_ID))  # pyright: ignore[reportPrivateUsage]


def test_an_id_opened_again_after_its_grace_starts_clean(data_dir: Path) -> None:
    """X opened as nico ends, its grace runs out, X opens again as luna and ends;
    the next reconnect inside the grace must find luna."""

    async def scenario(rig: Rig, clock: _Clock) -> None:
        first = await rig.live("first", page="page-first", persona="nico")
        session_id = first.session_id
        await rig.caught_up()
        await _ended(rig, first.connection.pc_id)
        clock.offset_s = _PAST_THE_GRACE_S
        assert rig.dispatcher.ephemeral_session(session_id) is None

        again = await _bound(rig, "again", session_id, "luna")
        await _ended(rig, again)
        clock.offset_s = _PAST_THE_GRACE_S + _GRACE_S - 1.0
        resumable = rig.dispatcher.ephemeral_session(session_id)
        print(f"[lifetime] reconnect finds {resumable!r}")
        assert resumable is not None
        assert resumable.persona == "luna", (
            "the second lifetime took the first one's persona"
        )

    _run(data_dir, scenario)


def test_an_expired_binding_hands_no_persona_to_the_workers(data_dir: Path) -> None:
    async def scenario(rig: Rig, clock: _Clock) -> None:
        first = await rig.live("first", page="page-first", persona="nico")
        session_id = first.session_id
        await rig.caught_up()
        await _ended(rig, first.connection.pc_id)
        clock.offset_s = _PAST_THE_GRACE_S
        personas = _personas(rig)
        print(f"[expired] personas={personas!r}")
        assert session_id not in personas, (
            "an expired binding still hands its persona to the workers"
        )

    _run(data_dir, scenario)


def test_a_forgotten_stored_id_is_unstored_when_bound_again(data_dir: Path) -> None:
    """Deletion and restore make main forget a stored id: bound again with no row,
    it is a conversation not yet stored, as any new one is."""

    async def scenario(rig: Rig, clock: _Clock) -> None:
        del clock
        session_id = rig.store.create_session()
        stored = await _bound(rig, "stored", session_id, None)
        await _ended(rig, stored)
        rig.store.delete_session(session_id)
        rig.dispatcher.forget_sessions([session_id])

        again = await _bound(rig, "again", session_id, "luna")
        live = rig.dispatcher.ephemeral_session(session_id)
        print(f"[forgotten] bound again: {live!r}")
        assert live is not None, "a forgotten id is still treated as stored"
        assert live.persona == "luna"
        await _ended(rig, again)

    _run(data_dir, scenario)


def test_an_offer_cancelled_before_it_binds_does_not_revive_an_expired_binding(
    data_dir: Path,
) -> None:
    """X opened as nico ends and its grace runs out; an offer naming X as luna is
    cancelled before its worker binds. The reservation carried X, and its end must
    not re-arm nico's binding."""

    async def scenario(rig: Rig, clock: _Clock) -> None:
        first = await rig.live("first", page="page-first", persona="nico")
        session_id = first.session_id
        await rig.caught_up()
        await _ended(rig, first.connection.pc_id)
        clock.offset_s = _PAST_THE_GRACE_S
        assert rig.dispatcher.ephemeral_session(session_id) is None

        abandoned = await rig.offered(
            "unopened", page="page-unopened", session=session_id, persona="luna"
        )
        await _ended(rig, abandoned.pc_id)
        revived = rig.dispatcher.ephemeral_session(session_id)
        print(f"[cancelled] after the unbound reservation: {revived!r}")
        assert revived is None, "an unbound reservation re-armed an expired binding"

    _run(data_dir, scenario)


def test_an_empty_stored_id_discarded_and_bound_again_is_unstored(
    data_dir: Path,
) -> None:
    """A stored but empty X ends; housekeeping removes its row; inside the grace X
    is bound again with no row, as luna. That bind replaces the old one, its
    persistence bit with it: X is a conversation not yet stored."""

    async def scenario(rig: Rig, clock: _Clock) -> None:
        del clock
        session_id = rig.store.create_session(persona="nico")
        stored = await _bound(rig, "stored", session_id, "nico")
        await _ended(rig, stored)
        assert rig.store.delete_session_if_empty(session_id)
        assert not rig.store.session_deleted(session_id)

        again = await _bound(rig, "again", session_id, "luna")
        live = rig.dispatcher.ephemeral_session(session_id)
        print(f"[discarded] bound again: {live!r}")
        await _ended(rig, again)
        assert live is not None, "the old binding's persisted bit survived the rebind"
        assert live.persona == "luna"

    _run(data_dir, scenario)


class _Forgets:
    """A gateway that only records what it was told to forget."""

    def __init__(self) -> None:
        self.forgotten: list[tuple[str, ...] | None] = []

    def forget_sessions(
        self, session_ids: tuple[str, ...] | None = None, *, account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> None:
        self.forgotten.append(session_ids)


@pytest.fixture
def forgets(client: HttpTestClient, monkeypatch: pytest.MonkeyPatch) -> _Forgets:
    app_module._construct_the_voice_gateway()  # pyright: ignore[reportPrivateUsage]
    gateway = _Forgets()
    monkeypatch.setattr(app_module, "_voice_gateway", gateway)
    return gateway


def test_deleting_a_conversation_makes_main_forget_its_id(
    client: HttpTestClient, data_dir: Path, forgets: _Forgets
) -> None:
    store = DataSovereignty(data_dir).store
    session_id = store.create_session()
    assert client.delete(f"/api/sessions/{session_id}").status_code == 200
    print(f"[delete] forgotten={forgets.forgotten!r}")
    assert forgets.forgotten == [(session_id,)]


def test_restoring_makes_main_forget_every_id(
    client: HttpTestClient, data_dir: Path, forgets: _Forgets
) -> None:
    store = DataSovereignty(data_dir).store
    store.create_session()
    snapshot = client.get("/api/data/export").content
    response = client.post(
        "/api/data/restore",
        files={"file": ("snapshot.json", snapshot, "application/json")},
    )
    assert response.status_code == 200, response.text
    print(f"[restore] forgotten={forgets.forgotten!r}")
    assert forgets.forgotten == [None]
