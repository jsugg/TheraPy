from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.suites.integration.test_insight_delivery_after_deletion import (
    _proposal,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.memory.finalizer import FinalizesHere, drain_session_finalizers
from therapy.voice.workers.dispatch_state import AccountId, SessionId, Slot, SlotAddress
from therapy.voice.workers.finalization import SessionClosings


def test_an_unstored_delivery_is_detached_when_its_ordinary_grace_expires(
    tmp_path: Path,
) -> None:
    store, model, service, _, _, _ = _proposal(tmp_path)
    session = "f" * 32
    assert not store.has_session(session)
    assert service.next_for_topic("lunch", session) is not None
    [before] = service.list()

    class Workers:
        def session_slots(
            self, account: AccountId, session: SessionId
        ) -> tuple[Slot, ...]:
            return ()

        def recovering(self, account: AccountId, session: SessionId) -> bool:
            return False

        def finalize_start(
            self, to: SlotAddress, session: SessionId, lease_g: int
        ) -> bool:
            return False

        def finalize_revoke(self, to: SlotAddress, session: SessionId) -> None:
            pass

    async def scenario() -> None:
        errors: list[Exception] = []
        home = FinalizesHere(
            store, lambda: model, is_hosted=lambda _: False, test_mode=True
        )
        closings = SessionClosings(
            grace_s=5.0,
            home=home,
            workers=Workers(),
            report=lambda _operation, error: errors.append(error),
        )
        closings._ask(AccountId("default"), SessionId(session), None)  # pyright: ignore[reportPrivateUsage]
        [closing] = closings._closings.values()  # pyright: ignore[reportPrivateUsage]
        assert closing.timer is not None
        assert 4.9 <= closing.timer.when() - asyncio.get_running_loop().time() <= 5.0
        closing.timer.cancel()
        closings._expired(closing)  # pyright: ignore[reportPrivateUsage]
        await asyncio.gather(*tuple(closings._reads))  # pyright: ignore[reportPrivateUsage]
        await drain_session_finalizers(3.0)
        closings.close()
        assert errors == []

    with finalizing_runner(5.0) as runner:
        runner.run(scenario())

    [after] = service.list()
    assert after["delivery_session_id"] is None
    for field in ("state", "delivery_token", "delivered_at"):
        assert after[field] == before[field]
    assert not store.has_session(session)


@pytest.mark.parametrize("lease", [None, 0, 4])
def test_only_an_unstored_unleased_finalizer_can_detach_a_missing_session(
    tmp_path: Path, lease: int | None
) -> None:
    store, _, service, _, _, _ = _proposal(tmp_path)
    session = "f" * 32
    assert service.next_for_topic("lunch", session) is not None

    assert not store.delete_session_if_empty(session, lease_g=lease)

    [row] = service.list()
    assert row["delivery_session_id"] == (session if lease == 4 else None)
    assert row["state"] == "delivered"


def test_materialization_and_a_hosted_resume_keep_the_delivery_at_expiry(
    tmp_path: Path,
) -> None:
    store, _, service, _, _, _ = _proposal(tmp_path)
    session = "f" * 32
    assert service.next_for_topic("lunch", session) is not None
    before = service.list()
    store.ensure_session(session, lease_g=4)

    assert not store.delete_session_if_empty(session, lease_g=0)

    assert service.list() == before
    assert store.has_session(session)


def test_an_insight_bound_to_a_live_hosted_conversation_cannot_be_deleted(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_app_singletons: None,
) -> None:
    """A live hosted conversation refuses DELETE with 409 and keeps its insight.

    Uses `clean_app_singletons` rather than `client`: `_hosted` installs its own
    dispatcher on `app_mod._voice_gateway` and calls routes over ASGITransport
    without lifespan, so a competing `TestClient` lifespan would race
    `_build_the_voice_gateway` against `rig.dispatcher`.
    """
    del clean_app_singletons
    from tests.suites.integration.test_a_hosted_conversation_cannot_be_deleted_underneath_it import (
        _hosted,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.server import app as app_mod

    async def scenario() -> None:
        async with _hosted(data_dir, monkeypatch, "live") as hosted:
            _, _, service, _, _, _ = _proposal(data_dir)
            assert service.next_for_topic("lunch", hosted.session_id) is not None
            before = service.list()
            assert app_mod._session_is_hosted(hosted.session_id), (  # pyright: ignore[reportPrivateUsage]
                "Test setup failed: the conversation lost its hosted worker before DELETE"
            )
            response = await hosted.http.delete(f"/api/sessions/{hosted.session_id}")
            assert response.status_code == 409
            assert hosted.store.has_session(hosted.session_id)
            assert service.list() == before

    with finalizing_runner(5.0) as runner:
        runner.run(scenario())
