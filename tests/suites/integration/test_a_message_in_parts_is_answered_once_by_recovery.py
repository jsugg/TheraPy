"""A hands-free message the page cut into parts is one message to whoever answers it,
the server's recovery included: one reply, to all of it, in the order it was spoken
(owner decision 2026-12-10). Messages held to talk stay one message each.

The parts enter as the page sends them, over the data channel or over HTTP. Main's real
dispatcher and sweep then start the real recovery job, which runs the real pipeline.
Only the recogniser, the model and the voice are stand-ins.

Each case runs with the model faster than the next part's words (`quick-reply`) and
slower (`slow-reply`).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration.test_voice_turn_pipeline import (
    _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
    _Driven,  # pyright: ignore[reportPrivateUsage]
    _HandOffPeers,  # pyright: ignore[reportPrivateUsage]
    _promoted,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_driven,  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.hosted_workers import hosted_workers
from tests.utils.type_contracts import HttpTestClient
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline, runtime
from therapy.memory import MemoryStore
from therapy.voice.contracts import SessionTarget, WebRTCOffer
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import AccountId, SessionId

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fixed_session_artifacts")]

type _Mode = Literal["hands_free", "manual"]

_WORDS = (
    "I went to the lake on Sunday",
    "and the water was cold",
    "so I only stayed ten minutes.",
)
_PCM = b"\x10\x27\xf0\xd8" * 800
_WITHIN_S = 60.0


#: Longer than the stand-in recogniser takes over every part left.
_SLOW_REPLY_S = 3.0
_RECOGNISED_IN_S = 0.3
_BOTH_SPEEDS = pytest.mark.parametrize(
    "answers_after_s", [0.0, _SLOW_REPLY_S], ids=["quick-reply", "slow-reply"]
)


@dataclass
class _Model:
    """What the model was asked, how long it takes to answer, and a gate on it."""

    answers_after_s: float = 0.0
    asked: list[list[str]] = field(default_factory=list[list[str]])
    may_answer: asyncio.Event | None = None


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _Model:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    record = _Model()

    class Asked(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMContextFrame):
                record.asked.append(
                    [
                        str(message.get("content"))
                        for message in frame.context.get_messages()
                        if isinstance(message, dict) and message.get("role") == "user"
                    ]
                )
                await asyncio.sleep(record.answers_after_s)
                if record.may_answer is not None:
                    await record.may_answer.wait()
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", Asked)
    return record


def _state(turn_id: str) -> str | None:
    intake = MemoryStore().voice_intake(turn_id, include_pcm=False)
    return None if intake is None else intake.state


def _replies(session_id: str, turns: Sequence[str]) -> list[tuple[str, ...]]:
    """The turns each stored reply answers, in the order the replies are shown."""
    store = MemoryStore()
    answered_by: dict[int, list[str]] = {}
    for turn_id in turns:
        intake = store.voice_intake(turn_id, include_pcm=False)
        assert intake is not None
        assert intake.assistant_turn_id is not None, f"{turn_id} has no reply"
        answered_by.setdefault(intake.assistant_turn_id, []).append(turn_id)
    shown = [turn for turn in store.session_turns(session_id) if turn["role"] == "assistant"]
    for turn in shown:
        assert turn["audio_path"], f"a reply without its voice: {turn['id']}"
    return [tuple(answered_by.get(int(str(turn["id"])), ())) for turn in shown]


async def _send(
    handler: Callable[..., object], transport: object, turn_id: str, mode: _Mode
) -> None:
    """One recording as the page sends it, with the floor messages hands-free adds."""

    async def speaking(active: bool, seq: int) -> None:
        if mode == "hands_free":
            await handler(  # type: ignore[misc]
                transport,
                {
                    "type": "user_speaking", "active": active, "turn_id": turn_id,
                    "seq": seq, "reason": "onset" if active else "endpoint",
                },
                "test-client",
            )

    await speaking(True, 1)
    await _deliver_audio_turn(handler, transport, turn_id, capture_mode=mode)  # type: ignore[arg-type]
    await speaking(False, 2)


def _say_then_lose_the_worker(
    monkeypatch: pytest.MonkeyPatch,
    session_id: str,
    turns: Sequence[str],
    mode: _Mode,
    *,
    recognized: int = 0,
) -> None:
    """The recordings, stored by a live conversation whose worker ends with the first
    `recognized` of them in words and none of them answered."""

    async def drive(driven: _Driven) -> None:
        assert driven.handler is not None
        for turn_id in turns:
            await _send(driven.handler, driven.transport, turn_id, mode)
        await _until(
            lambda: all(_state(turn_id) is not None for turn_id in turns), "all stored", _WITHIN_S
        )
        await _until(
            lambda: sum(_state(turn_id) == "transcribed" for turn_id in turns) >= recognized,
            f"{recognized} recognized",
            _WITHIN_S,
        )
        driven.bot.cancel()

    with monkeypatch.context() as spoken:
        spoken.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
        never = asyncio.Event()
        heard = iter(range(len(turns)))

        class Heard(asyncio.Event):
            async def wait(self) -> Literal[True]:
                return True if next(heard) < recognized else await never.wait()

        _simulate_stt_on_release(spoken, _WORDS, blocked_until=Heard())

        class Silent(pipeline.DeterministicTestLLM):
            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, LLMContextFrame):
                    await never.wait()
                await super().process_frame(frame, direction)

        spoken.setattr(pipeline, "DeterministicTestLLM", Silent)
        run = _run_bot_driven(
            spoken, drive, session_id=session_id, pc_id="live-page", join_s=_WITHIN_S
        )
    assert run.returned, "the live conversation did not end"
    states = [_state(turn_id) for turn_id in turns]
    assert states == ["transcribed"] * recognized + ["pending_transcription"] * (
        len(turns) - recognized
    ), states


def _upload(client: HttpTestClient, session_id: str, turn_id: str, mode: _Mode) -> None:
    """One recording as the page's outbox posts it."""
    response = client.post(
        f"/api/sessions/{session_id}/voice-turns/{turn_id}?capture_mode={mode}",
        content=_PCM,
        headers={"Content-Type": "application/octet-stream", "X-Therapy-Account": "local"},
    )
    assert response.status_code == 202, response.text


def _recover(
    data_dir: Path, session_id: str, turns: Sequence[str], arrives: Callable[[], None] | None = None
) -> None:
    """Main finds the session's work, nobody hosting it, and has a worker finish it."""

    async def run() -> None:
        async with hosted_workers(
            data_dir,
            count=1,
            recovery_runner=runtime._default_recovery_runner,  # pyright: ignore[reportPrivateUsage]
        ) as rig:
            if arrives is not None:
                await asyncio.to_thread(arrives)
            await _until(
                lambda: all(_state(turn_id) == "completed" for turn_id in turns),
                "every recording answered",
                _WITHIN_S,
            )
            await _until(
                lambda: (
                    not rig.dispatcher.recovering(
                        AccountId(DEFAULT_ACCOUNT_ID), SessionId(session_id)
                    )
                ),
                "the recovery ended",
                _WITHIN_S,
            )

    with finalizing_runner(5.0) as runner:
        runner.run(run())


@pytest.fixture
def session_id(data_dir: Path) -> str:
    return MemoryStore(data_dir).create_session()


@pytest.fixture
def turns() -> tuple[str, ...]:
    return tuple(str(uuid.uuid4()) for _ in _WORDS)


def _assert_answered(
    session_id: str, turns: tuple[str, ...], mode: _Mode, model: _Model
) -> None:
    replies = [
        tuple(turns.index(turn) + 1 for turn in answered)
        for answered in _replies(session_id, turns)
    ]
    wanted = [(1, 2, 3)] if mode == "hands_free" else [(1,), (2,), (3,)]
    assert replies == wanted, f"{mode}: the replies answer parts {replies}, asked {model.asked}"
    if mode == "hands_free":
        assert model.asked[-1] == list(_WORDS)


@_BOTH_SPEEDS
@pytest.mark.parametrize(
    "recognized", [0, 1, 2, 3],
    ids=["none-recognised", "first-recognised", "two-recognised", "all-recognised"],
)
@pytest.mark.parametrize("mode", ["hands_free", "manual"])
def test_a_lost_worker_leaves_one_reply_to_each_message(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: tuple[str, ...],
    model: _Model, mode: _Mode, recognized: int, answers_after_s: float,
) -> None:
    """The worker ends with every part stored. Reddening value: a hands-free message
    with a reply to each part, or messages held to talk sharing one."""
    _say_then_lose_the_worker(monkeypatch, session_id, turns, mode, recognized=recognized)
    model.answers_after_s = answers_after_s
    _simulate_stt_on_release(monkeypatch, _WORDS[recognized:], delay_s=_RECOGNISED_IN_S)
    _recover(data_dir, session_id, turns)
    _assert_answered(session_id, turns, mode, model)


@_BOTH_SPEEDS
@pytest.mark.parametrize("mode", ["hands_free", "manual"])
@pytest.mark.usefixtures("clean_app_singletons")
def test_parts_uploaded_with_nobody_in_the_conversation_get_one_reply_to_each_message(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: tuple[str, ...],
    model: _Model, mode: _Mode, answers_after_s: float,
) -> None:
    """Kept while offline, posted together. Reddening values: as above."""
    _upload_and_recover(
        monkeypatch, data_dir, session_id, turns, mode, model, answers_after_s, apart_s=0.0
    )
    _assert_answered(session_id, turns, mode, model)


@_BOTH_SPEEDS
@pytest.mark.usefixtures("clean_app_singletons")
def test_parts_that_open_their_conversation_get_one_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, turns: tuple[str, ...], model: _Model,
    answers_after_s: float,
) -> None:
    """Spoken offline in a new conversation: the first upload is what stores it."""
    session_id = uuid.uuid4().hex
    _upload_and_recover(
        monkeypatch, data_dir, session_id, turns, "hands_free", model, answers_after_s, apart_s=0.0
    )
    _assert_answered(session_id, turns, "hands_free", model)


@_BOTH_SPEEDS
@pytest.mark.usefixtures("clean_app_singletons")
def test_parts_uploaded_as_each_is_spoken_get_one_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: tuple[str, ...],
    model: _Model, answers_after_s: float,
) -> None:
    """No conversation, yet each part is posted as the page cuts it, the next one still
    being spoken. Reddening value: a reply before the message is over."""
    _upload_and_recover(
        monkeypatch, data_dir, session_id, turns, "hands_free", model, answers_after_s,
        apart_s=answers_after_s + 2.0,
    )
    _assert_answered(session_id, turns, "hands_free", model)


@pytest.mark.usefixtures("clean_app_singletons")
def test_a_pause_longer_than_the_floor_is_held_ends_the_message(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: tuple[str, ...],
    model: _Model,
) -> None:
    """Nobody can say they are still speaking, so past that pause each is a message."""
    _upload_and_recover(
        monkeypatch, data_dir, session_id, turns, "hands_free", model, 0.0,
        apart_s=pipeline.USER_FLOOR_TTL_S + 3.0,
    )
    assert _replies(session_id, turns) == [(turn,) for turn in turns]


def _upload_and_recover(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: Sequence[str],
    mode: _Mode, model: _Model, answers_after_s: float, *, apart_s: float,
) -> None:
    from therapy.server import app as app_mod

    model.answers_after_s = answers_after_s
    _simulate_stt_on_release(monkeypatch, _WORDS, delay_s=_RECOGNISED_IN_S)
    client = cast(HttpTestClient, TestClient(app_mod.app))

    def arrives() -> None:
        for turn_id in turns:
            _upload(client, session_id, turn_id, mode)
            time.sleep(apart_s)

    _recover(data_dir, session_id, turns, arrives)


@_BOTH_SPEEDS
def test_a_dropped_connection_whose_worker_lives_leaves_one_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: tuple[str, ...],
    model: _Model, answers_after_s: float,
) -> None:
    """The worker is still there, so the conversation itself finishes the parts."""
    del data_dir
    model.answers_after_s = answers_after_s
    dropped = asyncio.Event()
    _simulate_stt_on_release(
        monkeypatch, _WORDS, blocked_until=dropped, delay_s=_RECOGNISED_IN_S
    )
    peers = _HandOffPeers()
    peers.install(monkeypatch)

    async def scenario() -> None:
        gateway = peers.gateway()
        try:
            live = await gateway.negotiate(
                WebRTCOffer(sdp="live", type="offer"),
                SessionTarget(session_id=session_id, new_session=False),
            )
            await _promoted(gateway)
            handler, transport = await peers.app_handler(live.pc_id)
            for turn_id in turns:
                await _send(handler, transport, turn_id, "hands_free")
            await _until(
                lambda: all(_state(turn_id) is not None for turn_id in turns),
                "all stored", _WITHIN_S,
            )
            await gateway.disconnect(live.pc_id, owner_left=True, pending_turn_ids=turns)
            dropped.set()
            await _until(
                lambda: all(_state(turn_id) == "completed" for turn_id in turns),
                "every part answered", _WITHIN_S,
            )
        finally:
            await gateway.close()

    with finalizing_runner(5.0) as runner:
        runner.run(scenario())
    _assert_answered(session_id, turns, "hands_free", model)


def test_a_running_recovery_leaves_what_is_said_after_the_return_to_the_conversation(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, session_id: str, turns: tuple[str, ...],
    model: _Model,
) -> None:
    """A job is writing the reply to an older message when the person is back and speaks
    a new one in two parts. Reddening value: the first of them answered while they are
    still speaking the second."""
    del data_dir
    older, first, second = turns
    _simulate_stt_on_release(monkeypatch, _WORDS)
    peers = _HandOffPeers()
    peers.install(monkeypatch)
    model.may_answer = asyncio.Event()

    async def scenario() -> None:
        assert model.may_answer is not None
        gateway = peers.gateway()
        try:
            MemoryStore().accept_voice_intake(session_id, older, _PCM, 16_000)
            await gateway.recover("recovery-older-message", session_id)
            await _until(lambda: bool(model.asked), "the job asked for a reply", _WITHIN_S)
            live = await gateway.negotiate(
                WebRTCOffer(sdp="back", type="offer"),
                SessionTarget(session_id=session_id, new_session=False),
            )
            await _promoted(gateway)
            handler, transport = await peers.app_handler(live.pc_id)

            async def speaking_the_second(seq: int, *, active: bool = True) -> None:
                await handler(
                    transport,
                    {
                        "type": "user_speaking", "active": active, "turn_id": second,
                        "seq": seq, "reason": "heartbeat" if active else "endpoint",
                    },
                    "test-client",
                )

            await _send(handler, transport, first, "hands_free")
            for seq in range(1, 11):
                await speaking_the_second(seq)
                if seq == 5:
                    model.may_answer.set()
                await asyncio.sleep(0.5)
            intake = MemoryStore().voice_intake(first, include_pcm=False)
            assert intake is not None
            answered_early = intake.assistant_turn_id is not None
            await _deliver_audio_turn(handler, transport, second, capture_mode="hands_free")
            await speaking_the_second(11, active=False)
            await _until(
                lambda: all(_state(turn_id) == "completed" for turn_id in turns),
                "every recording answered", _WITHIN_S,
            )
            assert not answered_early, (
                "the recovery job answered the first part while the person was still speaking: "
                f"asked {model.asked}"
            )
        finally:
            model.may_answer.set()
            await gateway.close()

    with finalizing_runner(5.0) as runner:
        runner.run(scenario())
    assert any({first, second} <= set(reply) for reply in _replies(session_id, turns))
