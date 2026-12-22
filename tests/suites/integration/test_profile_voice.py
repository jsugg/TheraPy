"""Name, age and date in a live voice conversation: spoken and typed turns, and an edit mid-way."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.suites.integration import test_voice_turn_pipeline as voice
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration

BORN = (datetime.now(UTC) - timedelta(days=100)).date().replace(year=1991, day=9)
SAID = f"{BORN.day} {BORN:%B}"


def _about(dispatch: voice._Dispatch) -> list[str]:  # pyright: ignore[reportPrivateUsage]
    return [content for content in dispatch.said("system") if "The person you are talking with" in content]


def test_every_reply_of_a_live_conversation_knows_the_person(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    dispatched = voice._record_dispatches(monkeypatch)  # pyright: ignore[reportPrivateUsage]
    store = MemoryStore()
    session_id = store.create_session()

    async def deliver(handler: voice._AppMessageHandler, transport: object) -> None:  # pyright: ignore[reportPrivateUsage]
        async def say(text: str, turn: int) -> None:
            await handler(transport, {"type": "user_text", "text": text}, "test-client")
            assert await voice._await_assistant_turns(session_id, turn)  # pyright: ignore[reportPrivateUsage]

        await say("Before the answers.", 1)
        await asyncio.to_thread(store.set_profile, name="Ana", birthday=BORN)
        await say("After the answers.", 2)
        await asyncio.to_thread(store.set_profile, name="Nita", celebrate=False)
        await say("After the change.", 3)

    voice._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, deliver, new_session=False, resume_session_id=session_id,
    )
    by_words = {
        words: dispatch for dispatch in dispatched
        for words in ("Before the answers.", "After the answers.", "After the change.")
        if words == dispatch.said("user")[-1]
    }
    assert _about(by_words["Before the answers."]) == []
    [first] = _about(by_words["After the answers."])
    assert '"Ana"' in first
    assert "years old" in first
    assert SAID in first
    [second] = _about(by_words["After the change."])
    assert '"Nita"' in second
    assert "Ana" not in second
    assert SAID not in second
