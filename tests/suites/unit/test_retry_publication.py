"""Host seam for canonical retry publication through the production-mode bot."""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.utils.retry_publication import RETRY_ORDERS, RetryOrder, RetryPublication
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.headless import HeadlessEndpoint, HeadlessTransport
from therapy.memory.store import MemoryStore
from therapy.voice.recovery_policy import VOICE_SYNTHESIS_ATTEMPTS


@pytest.mark.parametrize("order", RETRY_ORDERS)
def test_canonical_retry_through_real_scheduler_and_publication(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, order: RetryOrder,
) -> None:
    """Use a live in-process worker with no signals, peers or model services."""
    probe = RetryPublication(monkeypatch, MemoryStore(data_dir), order)

    class Transport(HeadlessTransport):
        def __init__(self, *, webrtc_connection: object, params: object) -> None:
            super().__init__()

    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", Transport)
    endpoint = cast(SmallWebRTCConnection, HeadlessEndpoint("canonical-retry-probe"))

    async def drive() -> None:
        bot = asyncio.create_task(pipeline.run_bot(
            endpoint, resume_session_id=probe.session, resume_session_resolved=True,
        ))

        async def stop() -> None:
            bot.cancel()

        driver = asyncio.create_task(probe.exercise(stop, connection=endpoint))
        try:
            done, _ = await asyncio.wait({driver, bot}, return_when=asyncio.FIRST_COMPLETED)
            if bot in done and not bot.cancelled():
                bot.result()
            if driver not in done and not probe.retirement:
                raise AssertionError("the real pipeline stopped before the retry probe finished")
            await driver
        finally:
            for task in (driver, bot):
                if not task.done():
                    task.cancel()
            await asyncio.gather(driver, bot, return_exceptions=True)

    asyncio.run(drive())
    probe.assert_final()


def test_join_budget_survives_old_writer_counter_skew_and_cannot_reset_a_live_sibling(
    tmp_path: Path,
) -> None:
    """A legacy low counter or failed revision is not authority over the answer."""
    store = MemoryStore(tmp_path)
    session = store.create_session()
    pcm = b"\x10\x27"

    def recognize(turn: str) -> tuple[int, str]:
        store.accept_voice_intake(session, turn, pcm, 16_000)
        intake = store.claim_voice_intake(turn, claimant=turn)
        assert intake is not None
        token = intake.claim_token
        assert token is not None
        written = store.add_turn_once(
            session, "user", "voice", "en", turn, client_turn_id=turn, voice_intake_claim=token,
        )
        return written.turn_id, token

    def historic_member(turn: str, state: str, retained: bytes) -> None:
        """Install the split histories the old writer was able to leave."""
        with closing(sqlite3.connect(store.db_path)) as connection, connection:
            connection.execute(
                """UPDATE voice_intake SET assistant_turn_id = ?, state = ?, pcm = ?, synthesis_attempts = 0,
                          recovery_voice_claims = 0, claim_token = NULL, claim_expires_at = NULL
                   WHERE client_turn_id = ?""",
                (answer.turn_id, state, retained, turn),
            )

    question, token = recognize("original")
    answer = store.commit_answer(session, question, "voice", "en", "canonical", claims={"original": token})
    for started in range(1, VOICE_SYNTHESIS_ATTEMPTS + 1):
        assert store.begin_voice_reply_synthesis(answer.turn_id, claim_token=token) == started
        permanent = started == VOICE_SYNTHESIS_ATTEMPTS
        assert store.expire_voice_reply_recovery(answer.turn_id, claim_token=token, permanent=permanent, retry_delay=0)
        if not permanent:
            [next_claim] = store.claim_pending_voice_replies(session, claimant="replacement")
            token = next_claim.claim_token
    for turn, state, retained in (("late", "transcribed", pcm), ("excluded", "failed", b"")):
        recognize(turn)
        historic_member(turn, state, retained)
    assert store.claim_pending_voice_replies(session, claimant="old-shape") == [], "failed history lost the budget"
    late = store.voice_intake("late")
    excluded = store.voice_intake("excluded")
    assert late is not None
    assert excluded is not None
    assert late.status == "audio_failed"

    assert store.retry_failed_voice_intake(session, "late", revision=late.revision) == "queued"
    assert store.voice_intake("excluded") == excluded
    [retry] = store.claim_pending_voice_replies(session, claimant="owner")
    assert retry.client_turn_ids == ("original", "late")
    assert store.begin_voice_reply_synthesis(answer.turn_id, claim_token=retry.claim_token) == 1
    historic_member("late", "failed", pcm)
    before = store.voice_intake("original")
    late = store.voice_intake("late")
    assert late is not None
    assert store.retry_failed_voice_intake(session, "late", revision=late.revision) == "already_queued"
    assert store.voice_intake("original") == before, "a failed sibling reset a live generation"
