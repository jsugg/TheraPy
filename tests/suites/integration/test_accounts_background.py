"""Work the server does on its own, outside any request, for every account.

The proactivity scheduler and the boot-time catch-up on finalization run for
the owner's data and for each invited account's, each in its own root.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from therapy.accounts.catalog import catalog_for
from therapy.accounts.scope import acting_for
from therapy.dialogue.outreach import ProactivityService
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.server import app as app_mod

pytestmark = pytest.mark.integration


@pytest.fixture
def member_root(data_dir: Path) -> Iterator[Path]:
    catalog = catalog_for(data_dir)
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider(
        "https://issuer.test", "member", None, invitation=token
    )
    root = catalog.account_root(member)
    assert root is not None
    app_mod.proactivity_service.cache_clear()
    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    app_mod._model.cache_clear()  # pyright: ignore[reportPrivateUsage]
    yield root
    app_mod.proactivity_service.cache_clear()
    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    app_mod._model.cache_clear()  # pyright: ignore[reportPrivateUsage]


def _enqueue_due(service: ProactivityService, key: str) -> str:
    due = datetime.now(UTC) - timedelta(minutes=1)
    return service.enqueue("greeting", due, idempotency_key=key)


def test_the_scheduler_delivers_each_accounts_due_outreach_in_its_own_root(
    data_dir: Path, member_root: Path
) -> None:
    owner_service = ProactivityService(data_dir)
    member_service = ProactivityService(member_root)
    owner_job = _enqueue_due(owner_service, "owner")
    member_job = _enqueue_due(member_service, "member")

    app_mod._EveryAccountsOutreach().tick()  # pyright: ignore[reportPrivateUsage]

    owner_jobs = {job["id"]: job["state"] for job in owner_service.jobs()}
    member_jobs = {job["id"]: job["state"] for job in member_service.jobs()}
    assert member_job not in owner_jobs
    assert owner_job not in member_jobs
    assert owner_jobs[owner_job] != "pending"
    assert member_jobs[member_job] != "pending"


def test_a_failing_account_does_not_stop_the_owners_outreach(
    data_dir: Path, member_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner_service = ProactivityService(data_dir)
    owner_job = _enqueue_due(owner_service, "owner")
    tick = ProactivityService.tick

    def broken_for_the_member(
        self: ProactivityService, *, now: datetime | None = None, limit: int = 10
    ) -> int:
        if self.data_dir == member_root:
            raise RuntimeError("member root unreadable")
        return tick(self, now=now, limit=limit)

    monkeypatch.setattr(ProactivityService, "tick", broken_for_the_member)

    app_mod._EveryAccountsOutreach().tick()  # pyright: ignore[reportPrivateUsage]

    assert {job["id"]: job["state"] for job in owner_service.jobs()}[
        owner_job
    ] != "pending"


def test_boot_catches_up_on_every_accounts_unfinished_conversations(
    data_dir: Path, member_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.memory import finalizer

    seen: list[tuple[Path, Path]] = []

    async def record(
        store: MemoryStore, *, user_model: UserModel, **_: object
    ) -> list[str]:
        seen.append((store.data_dir, user_model.data_dir))
        return [str(store.data_dir)]

    monkeypatch.setattr(finalizer, "finish_what_the_last_run_left", record)

    finished = asyncio.run(app_mod._catch_up_on_finalization())  # pyright: ignore[reportPrivateUsage]

    assert seen == [(data_dir, data_dir), (member_root, member_root)]
    assert finished == [str(data_dir), str(member_root)]


def test_background_work_for_an_account_uses_that_accounts_services(
    data_dir: Path, member_root: Path
) -> None:
    with acting_for("acct_member", member_root):
        service = app_mod.proactivity_service()
        assert service.data_dir == member_root
        assert service.model is not None
        assert service.model.data_dir == member_root
    assert app_mod.proactivity_service().data_dir == data_dir


def test_the_owners_outreach_service_is_ready_before_the_server_serves(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As before accounts: built at startup, so the first tick is not slowed by it."""
    from fastapi.testclient import TestClient

    from therapy.dialogue import outreach

    async def no_ticks(self: outreach.ProactivityScheduler) -> None:
        await self._stop.wait()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(outreach.ProactivityScheduler, "run", no_ticks)
    app_mod.proactivity_service.cache_clear()
    try:
        with TestClient(app_mod.app):
            assert None in app_mod.proactivity_service._instances  # pyright: ignore[reportPrivateUsage]
    finally:
        app_mod.proactivity_service.cache_clear()
