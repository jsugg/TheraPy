"""A call hosted by a worker takes new work only while its sign-in is unlocked (ruling G).

Voice runs in worker processes, and main's link from a call to the sign-in that
offered it stays in main's memory. So main hands the worker that sign-in with the
offer, and the worker asks the catalog itself; a call it cannot tie to a sign-in
is treated as locked.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Final, cast

import pytest

from therapy.accounts.catalog import Catalog, catalog_for
from therapy.voice import peer_admission
from therapy.voice.contracts import SessionTarget, WebRTCAnswer
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.host import (
    WorkerHost,
    _Slot,  # pyright: ignore[reportPrivateUsage]
)
from therapy.voice.workers.protocol import CATALOGUE, ControlEnvelope
from therapy.voice.workers.service import CommandExecutor

ISSUER: Final = "https://issuer.test"


class _Gateway:
    def __init__(self) -> None:
        self.targets: list[SessionTarget] = []

    async def negotiate(self, offer: object, target: SessionTarget, ordering: object) -> WebRTCAnswer:
        del offer, ordering
        self.targets.append(target)
        return WebRTCAnswer(sdp="v=0\r\n", type="answer", pc_id=f"pc-{len(self.targets)}")


@pytest.fixture
def accounts_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Catalog:
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(peer_admission, "_admission", None)
    return catalog_for(tmp_path)


def _sign_in(catalog: Catalog) -> str:
    invitation, _ = catalog.create_invitation(ttl_seconds=60)
    account = catalog.sign_in_with_provider(ISSUER, uuid.uuid4().hex, None, invitation=invitation)
    signed_in = catalog.resolve_session(catalog.issue_session(account, method="google"))
    assert signed_in is not None
    return signed_in.session_id


def _body(sign_in: str | None, *, send: bool = True) -> dict[str, object]:
    target: dict[str, object] = {
        "session_id": None,
        "new_session": True,
        "persona": None,
        "materialization_grant": None,
        "session_personas": {},
    }
    if send:
        target["sign_in"] = sign_in
    return {
        "slot": "s1",
        "expect_v": 0,
        "offer": {"sdp": "v=0\r\n", "type": "offer"},
        "target": target,
        "supersedes": [],
        "page": {"client_id": None, "seq": None, "shows_ack": False},
    }


async def _host_a_call(body: dict[str, object]) -> tuple[WorkerHost, str]:
    gateway = _Gateway()

    async def factory(_authority: object) -> object:
        return gateway

    host = WorkerHost(
        CommandExecutor(ControlEnvelope("b" * 32, 1, uuid.uuid4().hex), worker_count=2),
        gateway=cast("object", factory),  # pyright: ignore[reportArgumentType]
    )
    host._refill_certificates = lambda: None  # type: ignore[method-assign]
    host.install()
    reply = await host._negotiated(_Slot(id="s1", account=DEFAULT_ACCOUNT_ID, v=0), body)  # pyright: ignore[reportPrivateUsage]
    return host, cast(str, reply.body["pc_id"])


def test_mains_negotiate_may_name_the_sign_in() -> None:
    valid_target = CATALOGUE["negotiate"].body.value_of("target")
    assert valid_target(_body("a-sign-in")["target"])
    assert valid_target(_body(None, send=False)["target"])
    assert not valid_target(_body("")["target"])


def test_a_worker_hosted_call_follows_its_sign_ins_lock(accounts_on: Catalog) -> None:
    sign_in = _sign_in(accounts_on)
    accounts_on.set_pin(sign_in, "2468")

    async def scenario() -> tuple[bool, bool, bool]:
        _host, pc_id = await _host_a_call(_body(sign_in))
        admission = peer_admission.current()
        assert admission is not None
        unlocked = admission(pc_id)
        accounts_on.lock(sign_in)
        locked = admission(pc_id)
        return unlocked, locked, admission("pc-not-here")

    assert asyncio.run(scenario()) == (True, False, False)


def test_a_worker_hosted_call_main_tied_to_no_sign_in_is_locked(accounts_on: Catalog) -> None:
    del accounts_on

    async def scenario() -> bool:
        _host, pc_id = await _host_a_call(_body(None, send=False))
        admission = peer_admission.current()
        assert admission is not None
        return admission(pc_id)

    assert asyncio.run(scenario()) is False


def _active_at(catalog: Catalog, sign_in: str) -> float:
    with catalog._connect() as connection:  # pyright: ignore[reportPrivateUsage]
        row = connection.execute(
            "SELECT active_at FROM sign_in_sessions WHERE id = ?", (sign_in,)
        ).fetchone()
    return float(row[0])


def test_use_of_a_worker_hosted_call_is_use_of_its_sign_in(
    accounts_on: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(peer_admission, "_use", None)
    sign_in = _sign_in(accounts_on)
    accounts_on.set_pin(sign_in, "2468")
    earlier = time.time() - 30
    with accounts_on._write() as connection:  # pyright: ignore[reportPrivateUsage]
        connection.execute(
            "UPDATE sign_in_sessions SET active_at = ? WHERE id = ?", (earlier, sign_in)
        )

    async def scenario() -> tuple[float, float]:
        _host, pc_id = await _host_a_call(_body(sign_in))
        peer_admission.note_use("pc-not-here")
        untouched = _active_at(accounts_on, sign_in)
        peer_admission.note_use(pc_id)
        return untouched, _active_at(accounts_on, sign_in)

    untouched, used = asyncio.run(scenario())
    assert untouched == earlier
    assert used > earlier + 25
