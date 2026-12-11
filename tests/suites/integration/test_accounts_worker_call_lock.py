"""Main hands a worker the sign-in that offered a call; the worker asks its lock (ruling G)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest

from tests.utils.hosted_workers import heard, hosted_workers
from therapy.accounts.catalog import catalog_for
from therapy.voice import peer_admission
from therapy.voice.contracts import OfferOrderingToken, SessionTarget, WebRTCOffer

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]


def _sign_in(data_dir: Path) -> str:
    catalog = catalog_for(data_dir)
    invitation, _ = catalog.create_invitation(ttl_seconds=60)
    account = catalog.sign_in_with_provider(
        "https://issuer.test", uuid.uuid4().hex, None, invitation=invitation
    )
    signed_in = catalog.resolve_session(catalog.issue_session(account, method="google"))
    assert signed_in is not None
    catalog.set_pin(signed_in.session_id, "2468")
    return signed_in.session_id


def _offer(data_dir: Path, sign_in: str | None) -> tuple[list[Mapping[str, object]], list[bool]]:
    async def run() -> tuple[list[Mapping[str, object]], list[bool]]:
        async with hosted_workers(data_dir, count=1) as rig:
            negotiated = heard(rig.workers[1], "negotiate")
            answer = await rig.dispatcher.negotiate(
                WebRTCOffer(sdp="v=0\r\nworker-lock", type="offer"),
                SessionTarget(session_id=None, new_session=True, sign_in=sign_in),
                OfferOrderingToken("page", 1),
            )
            admission = peer_admission.current()
            admits: list[bool] = []
            if admission is not None:
                admits.append(admission(answer.pc_id))
                if sign_in is not None:
                    catalog_for().lock(sign_in)
                    admits.append(admission(answer.pc_id))
            return negotiated, admits

    return asyncio.run(run())


def test_a_worker_hosted_call_follows_the_lock_of_the_sign_in_that_offered_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setattr(peer_admission, "_admission", None)
    sign_in = _sign_in(data_dir)

    negotiated, admits = _offer(data_dir, sign_in)

    target = cast("Mapping[str, object]", negotiated[0]["target"])
    assert target["sign_in"] == sign_in
    assert admits == [True, False]


def test_with_accounts_on_a_call_tied_to_no_sign_in_is_locked(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setattr(peer_admission, "_admission", None)

    negotiated, admits = _offer(data_dir, None)

    assert "sign_in" not in cast("Mapping[str, object]", negotiated[0]["target"])
    assert admits == [False]


def test_with_accounts_off_negotiate_is_as_before_and_admits_everything(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_AUTH", raising=False)
    monkeypatch.setattr(peer_admission, "_admission", None)

    negotiated, admits = _offer(data_dir, None)

    assert set(cast("Mapping[str, object]", negotiated[0]["target"])) == {
        "session_id",
        "new_session",
        "persona",
        "materialization_grant",
        "session_personas",
    }
    assert admits == []
