"""A destructive operation's freeze, over conversations that run in workers (§6.1, LD13).

`test_one_destructive_data_operation_runs_at_a_time.py` holds these rules against a
gateway that answers anything. Here the gateway is the real dispatcher over real
worker hosts, so "no slot was created" is read off main's metadata. A destructive
operation is frozen first and checked after, and only its own token ends the freeze.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import pytest

from tests.utils.hosted_workers import Rig, hosted_workers, until
from therapy.data import DataSovereignty
from therapy.server import app as app_mod
from therapy.voice import attention

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_pipecat,
    pytest.mark.raw_metrics,
]

_WITHIN_S = 5.0
_OFFER = {"sdp": "v=0", "type": "offer"}
_DELETE_EVERYTHING = {"confirmation": "DELETE EVERYTHING"}


class _Pool:
    """The worker pool, as far as a destructive operation reaches it."""

    def __init__(self) -> None:
        self.recycled = 0

    def recycle(self) -> None:
        self.recycled += 1


def _forget_data_services() -> None:
    for name in ("_store", "_model", "_research", "_insights", "_data"):
        getattr(app_mod, name).cache_clear()
    if hasattr(app_mod.proactivity_service, "cache_clear"):
        app_mod.proactivity_service.cache_clear()


@pytest.fixture(autouse=True)
def fresh_data_services(data_dir: Path) -> Iterator[None]:
    del data_dir  # the fixture's isolation is its effect
    _forget_data_services()
    yield
    _forget_data_services()


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@dataclass(eq=False, slots=True)
class _Served:
    rig: Rig
    pool: _Pool
    http: httpx.AsyncClient

    @property
    def no_slot(self) -> bool:
        return self.rig.dispatcher.lane_counts().quiescent

    async def offered(self) -> httpx.Response:
        return await self.http.post("/api/offer?new_session=1", json=_OFFER)


@asynccontextmanager
async def _served(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[_Served, None]:
    """The app's handlers over the real dispatcher, with no lifespan."""
    async with hosted_workers(data_dir) as rig:
        pool = _Pool()
        monkeypatch.setattr(app_mod, "_voice_gateway", rig.dispatcher)
        monkeypatch.setattr(app_mod, "_worker_pool", pool)
        monkeypatch.setattr(app_mod, "_prewarm_done", True)
        transport = httpx.ASGITransport(app=app_mod.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://therapy", timeout=_WITHIN_S
        ) as http:
            yield _Served(rig, pool, http)


def _refusal(response: httpx.Response) -> tuple[int, object]:
    """Its status, and the named reason of a refusal that has one."""
    detail = cast("dict[str, object]", response.json()).get("detail")
    named = cast("dict[str, object]", detail) if isinstance(detail, dict) else {}
    return response.status_code, named.get("reason")


def test_an_offer_during_a_restores_apply_creates_no_slot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Freeze (b). An offer during restore apply must leave no slot.
    Mutation: the freeze is taken after apply starts -> the offer holds a slot -> RED.
    """
    applying, release = threading.Event(), threading.Event()
    prepare_restore = DataSovereignty.prepare_restore

    def prepare_held_restore(
        self: DataSovereignty, snapshot: Mapping[str, object]
    ) -> Callable[[], dict[str, int | str]]:
        apply = prepare_restore(self, snapshot)

        def held_apply() -> dict[str, int | str]:
            applying.set()
            assert release.wait(_WITHIN_S), "the test never released restore apply"
            return apply()

        return held_apply

    monkeypatch.setattr(DataSovereignty, "prepare_restore", prepare_held_restore)

    async def run() -> None:
        async with _served(data_dir, monkeypatch) as served:
            exported = await served.http.get("/api/data/export")
            assert exported.status_code == 200, exported.text
            restoring = asyncio.create_task(
                served.http.post(
                    "/api/data/restore",
                    files={"file": ("snapshot.json", exported.content, "application/json")},
                )
            )
            try:
                assert await asyncio.to_thread(applying.wait, _WITHIN_S)
                offered = await served.offered()
                no_slot = served.no_slot
            finally:
                release.set()
            restored = await asyncio.wait_for(restoring, _WITHIN_S)
            assert _refusal(offered) == (503, "warming")
            assert no_slot, "an offer made under the freeze holds a slot"
            assert restored.status_code == 200, restored.text
            assert served.pool.recycled == 1

    asyncio.run(run())


def test_an_offer_whose_t1_came_first_refuses_the_restore(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Freeze (c): a slot is a conversation from T1, not from its first word. Mutation:
    the check counts committed slots only -> the restore runs under the offer -> RED."""

    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "0")

    async def run() -> None:
        async with _served(data_dir, monkeypatch) as served:
            exported = await served.http.get("/api/data/export")
            assert exported.status_code == 200, exported.text
            await served.rig.offered("first")
            refused = await served.http.post(
                "/api/data/restore",
                files={"file": ("snapshot.json", exported.content, "application/json")},
            )
            assert refused.status_code == 409, refused.text
            assert served.pool.recycled == 0
            assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run())


def test_a_refused_second_request_leaves_the_first_ones_freeze_over_offers(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Freeze (d), LD19. R2 is refused, and an offer during R1 still finds it frozen,
    until R1 ends with its own token. Mutation: a refused request unfreezes -> the offer
    lands a slot on a worker R1 is about to invalidate -> RED."""
    entered, let_go = threading.Event(), threading.Event()
    delete_all = DataSovereignty.delete_all

    def held_the_first_time(self: DataSovereignty) -> None:
        if not entered.is_set():
            entered.set()
            assert let_go.wait(_WITHIN_S), "the test never let the delete-all go"
        delete_all(self)

    monkeypatch.setattr(DataSovereignty, "delete_all", held_the_first_time)

    async def run() -> None:
        async with _served(data_dir, monkeypatch) as served:
            first = asyncio.create_task(
                served.http.request("DELETE", "/api/data", json=_DELETE_EVERYTHING)
            )
            assert await asyncio.to_thread(entered.wait, _WITHIN_S)
            try:
                second = await served.http.post(
                    "/api/data/restore",
                    files={"file": ("snapshot.json", b"{}", "application/json")},
                )
                offered = await served.offered()
                no_slot = served.no_slot
            finally:
                let_go.set()
            completed = await asyncio.wait_for(first, _WITHIN_S)
            assert second.status_code == 409, second.text
            assert _refusal(offered) == (503, "warming")
            assert no_slot, "R2's refusal let an offer through R1's freeze"
            assert completed.status_code == 200, completed.text
            await until(
                lambda: not app_mod._destructive_freeze.held,  # pyright: ignore[reportPrivateUsage]
                "R1 ended its freeze",
            )
            after = await served.offered()
            assert after.status_code == 200, after.text
            assert not served.no_slot

    asyncio.run(run())
