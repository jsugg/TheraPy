"""Application messages use the canonical transcript and voice paths."""
from __future__ import annotations

import asyncio
from typing import cast

import pytest

from tests.suites.integration.test_reply_plain_limit import (
    ReplyClock,
    ScriptedProvider,
    ask,
    assert_answer,
    send,
)
from tests.suites.integration.test_reply_plain_limit import rig as rig
from tests.suites.integration.test_voice_turn_pipeline import (
    _all_stored_assistant_turn_texts,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
    _recorded_assistant_transcripts,  # pyright: ignore[reportPrivateUsage]
    _recorded_outcomes,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore


@pytest.mark.parametrize("notice", ["intake_deadline", "empty_model", "language_refusal"])
def test_app_notice_is_stored_shown_and_spoken_once(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
    notice: str,
) -> None:
    clock, provider, spoken = rig
    voice_input = notice == "intake_deadline"
    session_id = None
    release = asyncio.Event()
    if voice_input:
        store = MemoryStore()
        session_id = store.create_session()
        store.add_turn(session_id, "user", "text", "en", "An earlier question.")
        monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 60.0)
    if notice == "intake_deadline":
        _simulate_stt_on_release(monkeypatch, "Here are the words.", blocked_until=release)
        expected = pipeline.reply_deadline_note("en")
        await_sleep = pipeline.asyncio.sleep

        async def hold_intake_timer(seconds: float) -> None:
            task = asyncio.current_task()
            if task is not None and task.get_name().startswith("therapy-voice-turn-deadline-"):
                await clock.sleep(seconds)
            else:
                await await_sleep(seconds)

        monkeypatch.setattr(pipeline.asyncio, "sleep", hold_intake_timer)
    elif notice == "empty_model":
        expected = "I'm still here — I lost my words for a moment. Could you say that again?"
    else:
        expected = "I can reply only in English, Spanish, or Portuguese."

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        try:
            if voice_input:
                await _deliver_audio_turn(handler, transport, "notice-recording")
                if notice == "intake_deadline":
                    await _until(lambda: bool(clock.waits), "voice intake watch armed", 2.0)
                    await clock.advance(90.0)
            else:
                if notice == "language_refusal":
                    await handler(transport, {"type": "reply_language", "language": "en"}, "test-client")
                await ask(handler, transport)
                await provider.opened.wait()
                if notice == "language_refusal":
                    await send(provider, "Estoy contigo. Podemos hablar de esto cuando quieras.")
                await send(provider, None)
            await assert_answer(expected, spoken, True)
            assert [cast(dict[str, object], item).get("text") for item in _recorded_assistant_transcripts()] == [expected]
            assert len(provider.calls) == (0 if voice_input else 1)
        finally:
            release.set()

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(
            monkeypatch, scenario, runner=runner, new_session=not voice_input,
            resume_session_id=session_id, resume_session_resolved=voice_input,
        )


def test_wordless_recordings_are_settled_without_any_reply(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    """Field, 2026-12-08: five quick taps on the mic got five spoken "could you repeat that?"."""
    _clock, provider, spoken = rig
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "An earlier question.")
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 60.0)
    taps = [f"wordless-tap-{index}" for index in range(5)]
    _simulate_stt_on_release(monkeypatch, (None,) * len(taps))

    def settled() -> list[tuple[object, object]]:
        return [
            (
                cast(dict[str, object], outcome).get("turn_id"),
                cast(dict[str, object], outcome).get("status"),
            )
            for outcome in _recorded_outcomes()
        ]

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        for count, turn_id in enumerate(taps, start=1):
            await _deliver_audio_turn(handler, transport, turn_id)
            await _until(
                lambda count=count: len(settled()) == count, f"{turn_id} settled", 3.0
            )
        assert settled() == [(turn_id, "unheard") for turn_id in taps]
        await asyncio.sleep(0.2)
        assert _recorded_assistant_transcripts() == [], (
            "a wordless recording was answered"
        )
        assert spoken == [], "a wordless recording was answered out loud"
        assert _all_stored_assistant_turn_texts() == [], (
            "a reply to a wordless recording was stored"
        )
        assert provider.calls == []

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(
            monkeypatch,
            scenario,
            runner=runner,
            new_session=False,
            resume_session_id=session_id,
            resume_session_resolved=True,
        )
    assert [turn["role"] for turn in store.session_turns(session_id)] == ["user"]


def test_reconnect_courtesy_stores_shows_and_speaks_one_model_answer(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    _clock, provider, spoken = rig
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I still need an answer.")
    expected = "I am here with you. We can take this one step at a time."
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.01)

    async def scenario(_handler: _AppMessageHandler, _transport: object) -> None:
        await provider.opened.wait()
        await send(provider, expected)
        await send(provider, None)
        await assert_answer(expected, spoken, True)
        assert len(provider.calls) == 1
        assert store.owed_reconnect_reply(session_id) is None
        assert [
            cast(dict[str, object], item).get("text")
            for item in _recorded_assistant_transcripts()
        ] == [expected]

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(
            monkeypatch,
            scenario,
            runner=runner,
            new_session=False,
            resume_session_id=session_id,
            resume_session_resolved=True,
        )


def test_canonical_voice_reply_identifies_the_voice_message_it_answers(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    _clock, provider, spoken = rig
    _simulate_stt_on_release(monkeypatch, "Here is my voice question.")
    expected = "I am here with you. We can take this one step at a time."

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await _deliver_audio_turn(handler, transport, "voice-notice-owner")
        await provider.opened.wait()
        await send(provider, expected)
        await send(provider, None)
        await assert_answer(expected, spoken, True)

        [message] = _recorded_assistant_transcripts()
        reply = cast(dict[str, object], message)
        assert reply.get("reply_to_voice_turn_ids") == ["voice-notice-owner"]
        [intake] = MemoryStore().session_voice_intakes(str(reply["session_id"]))
        assert intake.get("assistant_turn_id") == reply["id"]

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)
