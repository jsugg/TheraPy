"""/api/voice/stream admits exactly whom POST /api/offer admits, and no one else.

The public site has no auth layer in front of the app, so the handshake itself must
refuse another site, a signed-out browser and a locked sign-in. An invited account is
admitted, and what it streams lands in its own data root alone.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from websockets.exceptions import InvalidStatus

from tests.utils.accounts_mode import accounts_required
from tests.utils.untouched_root import root_state
from tests.utils.voice_stream_client import (
    Client,
    RunningServer,
    frames,
    serve,
    sha256,
    speech,
)
from therapy.accounts.catalog import catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.memory import MemoryStore
from therapy.server import app as app_module
from therapy.voice import stream_ingest

pytestmark = pytest.mark.integration

ISSUER = "https://issuer.test"


@dataclass
class Signed:
    server: RunningServer
    origin: str
    owner: str
    member: str
    member_root: Path
    owner_id: str = ""
    member_id: str = ""


@pytest.fixture
def signed(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, clean_app_singletons: None,
) -> Iterator[Signed]:
    hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: app_module._store(), lambda _: None))  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(app_module, "voice_stream_hub", hub)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    with accounts_required(monkeypatch):
        catalog = catalog_for(data_dir)
        owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
        owner = catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=owner_invite)
        member_invite, _ = catalog.create_invitation(ttl_seconds=3600)
        member = catalog.sign_in_with_provider(ISSUER, "member", None, invitation=member_invite)
        member_root = catalog.account_root(member)
        assert member_root is not None
        with serve(app_module.app) as server:
            host = server.url.split("/")[2]
            yield Signed(
                server,
                f"http://{host}",
                catalog.issue_session(owner, method="test"),
                catalog.issue_session(member, method="test"),
                member_root,
                owner,
                member,
            )


def _open(signed: Signed, token: str | None, **headers: str) -> Client:
    extra = dict(headers)
    if token is not None:
        extra["Cookie"] = f"{SESSION_COOKIE}={token}"
    return asyncio.run(_connect(signed.server.url, extra))


async def _connect(url: str, headers: dict[str, str]) -> Client:
    client = await Client.open(url, additional_headers=headers, origin=None)
    await client.ws.close()
    return client


def _refused(signed: Signed, token: str | None, **headers: str) -> int:
    with pytest.raises(InvalidStatus) as refused:
        _open(signed, token, **headers)
    return refused.value.response.status_code


def _lock(signed: Signed, token: str) -> None:
    headers = {"Cookie": f"{SESSION_COOKIE}={token}", "Origin": signed.origin}
    with httpx.Client(base_url=signed.origin, headers=headers) as http:
        assert http.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
        assert http.post("/api/auth/lock").status_code == 200


def test_the_owner_from_this_origin_is_admitted(signed: Signed) -> None:
    _open(signed, signed.owner, Origin=signed.origin, **{"Sec-Fetch-Site": "same-origin"})
    _open(signed, signed.owner, Origin=signed.origin)


def test_a_signed_out_handshake_is_refused(signed: Signed) -> None:
    assert _refused(signed, None, Origin=signed.origin) == 403
    assert _refused(signed, "not-a-session", Origin=signed.origin) == 403


def test_another_site_is_refused_even_with_the_owners_cookie(signed: Signed) -> None:
    assert _refused(signed, signed.owner, Origin="https://evil.example") == 403
    assert _refused(signed, signed.owner, Origin=signed.origin, **{"Sec-Fetch-Site": "cross-site"}) == 403
    assert _refused(signed, signed.owner, Origin=signed.origin, **{"Sec-Fetch-Site": "same-site"}) == 403


def test_an_invited_account_is_admitted_as_the_offer_admits_it(signed: Signed) -> None:
    _open(signed, signed.member, Origin=signed.origin, **{"Sec-Fetch-Site": "same-origin"})
    _open(signed, signed.member, Origin=signed.origin)
    assert _refused(signed, signed.member, Origin="https://evil.example") == 403


async def _signed_client(signed: Signed, token: str) -> Client:
    return await Client.open(
        signed.server.url,
        additional_headers={"Cookie": f"{SESSION_COOKIE}={token}", "Origin": signed.origin},
        origin=None,
    )


def test_an_invited_accounts_streamed_turn_lands_in_its_own_root_alone(
    signed: Signed, data_dir: Path
) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 2)
    MemoryStore(data_dir).create_session()
    owner_before = root_state(data_dir)

    async def scenario() -> None:
        client = await _signed_client(signed, signed.member)
        assert "refused" not in await client.begin("t-member", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        ack = await client.end("t-member", 0, len(pcm) // 2, sha256(pcm))
        assert ack["status"] == "accepted", ack
        await client.ws.close()

    asyncio.run(scenario())
    assert root_state(data_dir) == owner_before
    stored = MemoryStore(signed.member_root).voice_intake("t-member", include_pcm=True)
    assert stored is not None
    assert stored.session_id == session
    assert stored.pcm == pcm
    assert MemoryStore(data_dir).voice_intake("t-member") is None


def test_a_begin_that_names_an_account_must_name_the_signed_in_one(
    signed: Signed, data_dir: Path
) -> None:
    session, members = uuid4().hex, uuid4().hex
    pcm = speech(1600 * 2)

    async def send(client: Client, turn_id: str, session_id: str, account_id: str) -> dict[str, object]:
        progress = await client.begin(turn_id, session_id, account_id=account_id)
        if "refused" in progress:
            assert progress == {
                "type": "turn_progress", "turn_id": turn_id, "acked_samples": 0, "refused": "account_mismatch",
            }
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        return dict(await client.end(turn_id, 0, len(pcm) // 2, sha256(pcm)))

    async def scenario() -> None:
        owner = await _signed_client(signed, signed.owner)
        # The gateway keeps the owner's turns under "default"; the page knows its account id.
        assert (await send(owner, "t-owner-id", session, signed.owner_id))["status"] == "accepted"
        for wrong in ("default", "local", signed.member_id):
            ack = await send(owner, f"t-owner-as-{wrong}", session, wrong)
            assert (ack["status"], ack.get("reason")) == ("rejected", "account_mismatch"), (wrong, ack)
        await owner.ws.close()

        member = await _signed_client(signed, signed.member)
        ack = await send(member, "t-member-as-owner", members, signed.owner_id)
        assert (ack["status"], ack.get("reason")) == ("rejected", "account_mismatch"), ack
        assert (await send(member, "t-member-id", members, signed.member_id))["status"] == "accepted"
        await member.ws.close()

    asyncio.run(scenario())
    owners, theirs = MemoryStore(data_dir), MemoryStore(signed.member_root)
    assert [row["turn_id"] for row in owners.session_voice_intakes(session)] == ["t-owner-id"]
    assert [row["turn_id"] for row in theirs.session_voice_intakes(members)] == ["t-member-id"]
    assert owners.session_voice_intakes(members) == []


def test_an_invited_account_cannot_take_over_the_owners_open_turn(
    signed: Signed, data_dir: Path
) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 4)
    half = len(pcm) // 2

    async def scenario() -> None:
        owner = await _signed_client(signed, signed.owner)
        assert "refused" not in await owner.begin("t-owner", session)
        for start, chunk in frames(pcm[:half]):
            await owner.frame(0, start, chunk)
        await owner.expect("turn_progress", "t-owner", acked_samples=half // 2)
        owner.kill()
        await asyncio.sleep(0.2)

        member = await _signed_client(signed, signed.member)
        await member.send(
            {"type": "turn_resume", "turn_id": "t-owner", "session_id": session, "slot": 0}
        )
        resumed = await member.expect("turn_progress", "t-owner")
        assert resumed.get("refused") == "unknown_turn", resumed
        assert resumed["acked_samples"] == 0
        begun = await member.begin("t-owner", session, slot=1)
        assert begun.get("refused") == "busy", begun
        assert begun["acked_samples"] == 0
        await member.send(
            {
                "type": "turn_end",
                "turn_id": "t-owner",
                "first_sample": 0,
                "end_sample": len(pcm) // 2,
                "sha256": sha256(pcm),
            }
        )
        await member.expect("turn_progress", "t-owner", refused="unknown_turn")
        await member.ws.close()

        back = await _signed_client(signed, signed.owner)
        await back.send(
            {"type": "turn_resume", "turn_id": "t-owner", "session_id": session, "slot": 0}
        )
        progress = await back.expect("turn_progress", "t-owner")
        assert progress.get("refused") is None, progress
        assert progress["acked_samples"] == half // 2
        for start, chunk in frames(pcm[half:], half // 2):
            await back.frame(0, start, chunk)
        done = await back.end("t-owner", 0, len(pcm) // 2, sha256(pcm))
        assert done["status"] == "accepted", done
        await back.ws.close()

    asyncio.run(scenario())
    assert MemoryStore(signed.member_root).voice_intake("t-owner") is None
    owners = MemoryStore(data_dir).voice_intake("t-owner", include_pcm=True)
    assert owners is not None
    assert owners.pcm == pcm


def test_a_locked_sign_in_is_refused_and_a_lock_mid_socket_refuses_the_next_turn(
    signed: Signed, data_dir: Path
) -> None:
    del data_dir
    session = uuid4().hex
    pcm = speech(1600 * 2)

    async def scenario() -> None:
        client = await Client.open(
            signed.server.url,
            additional_headers={"Cookie": f"{SESSION_COOKIE}={signed.owner}", "Origin": signed.origin},
            origin=None,
        )
        assert "refused" not in await client.begin("t-before-lock", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        await asyncio.to_thread(_lock, signed, signed.owner)
        ack = await client.end("t-before-lock", 0, len(pcm) // 2, sha256(pcm))
        assert (ack["status"], ack.get("reason")) == ("rejected", "locked")
        progress = await client.begin("t-after-lock", session, slot=1)
        assert progress["refused"] == "locked"
        await client.frame(1, 0, pcm[:3200])
        ack = await client.end("t-after-lock", 0, 1600, sha256(pcm[:3200]))
        assert (ack["status"], ack.get("reason")) == ("rejected", "locked")
        await client.ws.close()

    asyncio.run(scenario())
    assert MemoryStore().voice_intake("t-before-lock") is None
    assert MemoryStore().voice_intake("t-after-lock") is None
    assert _refused(signed, signed.owner, Origin=signed.origin) == 403


def test_signing_out_mid_socket_refuses_the_open_turn(signed: Signed) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 2)

    async def scenario() -> None:
        client = await Client.open(
            signed.server.url,
            additional_headers={"Cookie": f"{SESSION_COOKIE}={signed.owner}", "Origin": signed.origin},
            origin=None,
        )
        assert "refused" not in await client.begin("t-signed-out", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        headers = {"Cookie": f"{SESSION_COOKIE}={signed.owner}", "Origin": signed.origin}
        async with httpx.AsyncClient(base_url=signed.origin, headers=headers) as http:
            assert (await http.post("/api/auth/sign-out")).status_code in (200, 204)
        ack = await client.end("t-signed-out", 0, len(pcm) // 2, sha256(pcm))
        assert (ack["status"], ack.get("reason")) == ("rejected", "locked")
        await client.ws.close()

    asyncio.run(scenario())
    assert MemoryStore().voice_intake("t-signed-out") is None
    assert _refused(signed, signed.owner, Origin=signed.origin) == 403


def test_a_page_on_another_name_of_this_app_is_admitted(signed: Signed, monkeypatch: pytest.MonkeyPatch) -> None:
    host = signed.origin.removeprefix("http://")
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "http://therapy.example")
    _open(signed, signed.owner, Origin=signed.origin)
    assert _refused(signed, signed.owner, Origin="http://therapy.example.evil") == 403
    assert _refused(signed, signed.owner, Origin=f"http://other.{host}") == 403
    assert _refused(signed, signed.owner, Origin=signed.origin, **{"Sec-Fetch-Site": "cross-site"}) == 403
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://therapy.example")
    assert _refused(signed, signed.owner, Origin=signed.origin) == 403


def _disable(signed: Signed, account_id: str) -> None:
    headers = {"Cookie": f"{SESSION_COOKIE}={signed.owner}", "Origin": signed.origin}
    with httpx.Client(base_url=signed.origin, headers=headers) as http:
        disabled = http.post(f"/api/auth/accounts/{account_id}/disable")
        assert disabled.status_code == 200, disabled.text


def test_disabling_an_account_closes_its_open_socket_and_drops_its_open_turn(
    signed: Signed,
) -> None:
    member = signed.member_root.name
    session = uuid4().hex
    pcm = speech(1600 * 2)
    hub = app_module.voice_stream_hub

    async def scenario() -> tuple[int | None, int | None]:
        headers = {"Origin": signed.origin}
        mine = await Client.open(
            signed.server.url,
            additional_headers={**headers, "Cookie": f"{SESSION_COOKIE}={signed.member}"},
            origin=None,
        )
        owners = await Client.open(
            signed.server.url,
            additional_headers={**headers, "Cookie": f"{SESSION_COOKIE}={signed.owner}"},
            origin=None,
        )
        assert "refused" not in await mine.begin("t-member", session)
        for start, chunk in frames(pcm):
            await mine.frame(0, start, chunk)
        assert hub.stream(session, "t-member") is not None
        await asyncio.to_thread(_disable, signed, member)
        await asyncio.wait_for(mine.ws.wait_closed(), 5.0)
        assert hub.stream(session, "t-member") is None
        assert "refused" not in await owners.begin("t-owner", uuid4().hex)
        await owners.ws.close()
        return mine.ws.close_code, owners.ws.close_code

    member_code, owner_code = asyncio.run(scenario())
    assert member_code == 1008
    assert owner_code == 1000
    assert MemoryStore(signed.member_root).voice_intake("t-member") is None
