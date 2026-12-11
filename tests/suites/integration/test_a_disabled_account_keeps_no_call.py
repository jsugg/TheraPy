"""A disabled account's calls and attempts end at once, and no other account's do.

The real dispatcher over real worker hosts (`hosted_workers`): the account's live
conversation is retired and its attempt cancelled, so its worker lane frees and
main reports voice quiet for an erase, while the owner's call stays live.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.utils.hosted_workers import ACCOUNT_B, Rig, hosted_workers, state_of, until
from therapy.voice.fence import DEFAULT_ACCOUNT_ID

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]


def test_disconnecting_an_account_ends_its_call_and_attempt_and_frees_its_lane(
    data_dir: Path,
) -> None:
    async def scenario(rig: Rig) -> None:
        theirs = await rig.live("theirs", account=ACCOUNT_B, page="page-b")
        attempt = await rig.offered("attempt", account=ACCOUNT_B, page="page-b2")
        owners = await rig.live("owners", page="page-owner")
        pc_theirs, pc_owner = theirs.connection.pc_id, owners.connection.pc_id

        assert rig.dispatcher.disconnect_account(ACCOUNT_B) == 2

        await until(
            lambda: (
                state_of(rig, pc_theirs, ACCOUNT_B) is None
                and state_of(rig, attempt.pc_id, ACCOUNT_B) is None
            ),
            "the account's call and attempt ended",
        )
        await until(lambda: theirs.peer.disconnected, "its peer was closed")
        assert state_of(rig, pc_owner) == "live"
        assert not owners.peer.disconnected
        await rig.caught_up()
        # Its session is not left to close after a grace: nothing runs for it now.
        assert not rig.dispatcher.closes_session(ACCOUNT_B, theirs.session_id)
        assert not rig.dispatcher.closes_any_session()
        assert await rig.dispatcher.disconnect(pc_owner)
        await until(lambda: state_of(rig, pc_owner) is None, "the owner hung up")
        await until(lambda: rig.dispatcher.lane_counts().quiescent, "voice is quiet")
        await until(
            lambda: rig.dispatcher.closes_session(
                DEFAULT_ACCOUNT_ID, owners.session_id
            ),
            "the owner's session still closes after its grace",
        )

    async def run() -> None:
        async with hosted_workers(data_dir, count=3) as rig:
            await scenario(rig)

    asyncio.run(run())


def test_a_reenabled_accounts_next_call_closes_its_session_after_grace(
    data_dir: Path,
) -> None:
    async def scenario(rig: Rig) -> None:
        first = await rig.live("first", account=ACCOUNT_B, page="page-b1")
        assert rig.dispatcher.disconnect_account(ACCOUNT_B) == 1
        await until(
            lambda: state_of(rig, first.connection.pc_id, ACCOUNT_B) is None,
            "first call ended on disable",
        )
        await rig.caught_up()
        assert not rig.dispatcher.closes_session(ACCOUNT_B, first.session_id)

        second = await rig.live("second", account=ACCOUNT_B, page="page-b2")
        assert await rig.dispatcher.disconnect(
            second.connection.pc_id, account_id=ACCOUNT_B
        )
        await until(
            lambda: state_of(rig, second.connection.pc_id, ACCOUNT_B) is None,
            "second call hung up",
        )
        await until(
            lambda: rig.dispatcher.closes_session(ACCOUNT_B, second.session_id),
            "the re-enabled account's session closes after its grace",
        )

    async def run() -> None:
        async with hosted_workers(data_dir, count=2) as rig:
            await scenario(rig)

    asyncio.run(run())
