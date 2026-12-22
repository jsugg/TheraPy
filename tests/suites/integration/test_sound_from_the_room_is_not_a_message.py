"""Hands-free, a sound far below the person's own voice is not a message.

Field 2026-12-22: between two messages peaking at 22105 and 31400, a sound in the
room peaking at 1264 was transcribed, shown as the person's words and answered.
"""

from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from typing import Literal, cast
from unittest.mock import AsyncMock

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.suites.integration.inference_decoder_fixture import HEARD_ANY_VOICE
from tests.suites.integration.test_voice_turn_pipeline import (
    _a_stand_in_recogniser,  # pyright: ignore[reportPrivateUsage]
    _a_stand_in_service,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _await_user_turns_settled,  # pyright: ignore[reportPrivateUsage]
    _durable_acceptance,  # pyright: ignore[reportPrivateUsage]
    _recorded_assistant_transcripts,  # pyright: ignore[reportPrivateUsage]
    _recorded_outcomes,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _say_a_held_turn,  # pyright: ignore[reportPrivateUsage]
    _stored_user_turn_texts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline

pytestmark = pytest.mark.integration

Mode = Literal["manual", "hands_free"]
WORDS = {
    "pt": "Hoje eu acordei bem cansada.",
    "es": "Hoy me levanté muy cansada.",
    "en": "I woke up really tired today.",
}


def _voice(peak: int, seconds: float = 2.0) -> bytes:
    """Syllables on a 160 Hz voice with quiet around them, the loudest sample at `peak`."""
    t = np.arange(int(16_000 * seconds)) / 16_000
    said: NDArray[np.float64] = np.zeros_like(t)
    for k in range(1, 9):
        said += np.sin(2 * np.pi * 160 * k * t) / k
    said *= np.clip(np.sin(2 * np.pi * 2 * t), 0, None)
    said[:3200] = said[-6400:] = 0
    said *= peak / float(np.max(np.abs(said)))
    pcm: NDArray[np.int16] = np.rint(said).astype(np.int16)
    return pcm.tobytes()


class _Listener:
    """The real recogniser step, hearing words in whatever it is given."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, language: str = "pt") -> None:
        self._modes: dict[str, str] = {}
        monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
        self._stt = pipeline.MultilingualWhisperSTTService(capture_mode_of=self._modes.get)
        monkeypatch.setattr(self._stt, "push_frame", AsyncMock())
        monkeypatch.setattr(self._stt, "_decode_audio", AsyncMock(return_value=pipeline.DecodedUtterance(
            WORDS[language], language, 0.99, 1, 0, False, quality="high",
        )))

    def hears(self, *peaks: int, mode: Mode = "hands_free") -> list[bool]:
        return [asyncio.run(self._hear(peak, mode)) for peak in peaks]

    async def _hear(self, peak: int, mode: Mode) -> bool:
        turn = f"turn-{len(self._modes)}"
        self._modes[turn] = mode
        self._stt._recordings_awaiting_a_decode = deque([  # pyright: ignore[reportPrivateUsage]
            pipeline._HeardRecording(turn, "live", None),  # pyright: ignore[reportPrivateUsage]
        ])
        return bool([frame async for frame in self._stt.run_stt(_voice(peak))])


@pytest.mark.parametrize("language", ["pt", "es", "en"])
def test_a_sound_25_to_28_db_below_the_person_is_not_their_words(
    language: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, language)
    assert listener.hears(22105, 31400) == [True, True]
    assert listener.hears(1264, 864, 1504, 1064) == [False] * 4
    assert listener.hears(15000, 2753) == [True, True]


@pytest.mark.parametrize("language", ["pt", "es", "en"])
@pytest.mark.parametrize(
    "peaks",
    [
        pytest.param((1264, 1100, 900, 1600), id="soft-from-the-first-word"),
        pytest.param((400, 350, 600), id="whisper-from-the-first-word"),
        pytest.param((26000, 13000, 6500, 3300, 2600), id="drops-their-voice"),
        pytest.param((26000, 24000, 8000, 4000, 2700, 2700, 1400, 1000), id="keeps-getting-softer"),
        pytest.param((32767, 2100), id="loudest-possible-then-22-db-down"),
    ],
)
def test_a_quiet_person_is_heard(
    peaks: tuple[int, ...], language: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _Listener(monkeypatch, language).hears(*peaks) == [True] * len(peaks)


def test_push_to_talk_is_heard_at_any_level(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = _Listener(monkeypatch)
    assert listener.hears(22105, 31400, 1264, 400, mode="manual") == [True] * 4


def test_the_persons_level_is_learnt_from_push_to_talk_too(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = _Listener(monkeypatch)
    listener.hears(22105, 31400, mode="manual")
    assert listener.hears(1264) == [False]


def test_an_old_level_does_not_shut_the_person_out(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = _Listener(monkeypatch)
    listener.hears(31400, 31400)
    assert listener.hears(1264) == [False]
    monkeypatch.setattr(pipeline, "_OWN_LEVEL_KEPT_S", 0.0)
    assert listener.hears(1264) == [True]


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("answered_first", [True, False], ids=["after-the-reply", "before-the-reply"])
def test_sound_from_the_room_is_neither_kept_nor_answered(
    answered_first: bool, monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The field sequence through the whole conversation: two messages, two answers."""
    del data_dir
    socket, log = _a_stand_in_recogniser(
        monkeypatch, warm_horizon_s=30.0, decoder="create_any_voice_decoder",
    )

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await _durable_acceptance(handler, transport)
        async with _a_stand_in_service(socket):
            for count, peak in enumerate((22105, 31400), 1):
                await _say_a_held_turn(
                    handler, transport, f"said-{count}", _voice(peak), capture_mode="hands_free",
                )
                if count == 2 and not answered_first:
                    break
                assert await _await_user_turns_settled(count, timeout=15.0) == count
                async with asyncio.timeout(15.0):
                    while len(_recorded_assistant_transcripts()) < count:
                        await asyncio.sleep(0.02)
            await _say_a_held_turn(
                handler, transport, "from-the-room", _voice(1264), capture_mode="hands_free",
            )
            async with asyncio.timeout(15.0):
                while (
                    not _recorded_outcomes() and len(_stored_user_turn_texts()) < 3
                    or len(_recorded_assistant_transcripts()) < 2
                ):
                    await asyncio.sleep(0.02)
            await asyncio.sleep(1.0)

    with finalizing_runner(5.0) as scenario_runner:
        _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)

    assert _stored_user_turn_texts() == [HEARD_ANY_VOICE] * 2
    assert len(_recorded_assistant_transcripts()) == 2
    [outcome] = [cast("dict[str, object]", outcome) for outcome in _recorded_outcomes()]
    assert (outcome["turn_id"], outcome["status"]) == ("from-the-room", "unheard")
    assert outcome.get("quiet") is True, "the page would say it heard nothing"
    assert len(log.read_text().splitlines()) == 2


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    ("mode", "seconds", "quiet"),
    [("manual", 2.0, None), ("manual", 0.4, True), ("hands_free", 2.0, True)],
    ids=["a-held-button-is-told", "a-tap-is-not", "hands-free-is-not"],
)
def test_a_quiet_push_to_talk_message_with_no_words_is_told(
    mode: Mode, seconds: float, quiet: bool | None,
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    del data_dir
    socket, _ = _a_stand_in_recogniser(
        monkeypatch, warm_horizon_s=30.0, decoder="create_any_voice_decoder",
    )
    monkeypatch.setattr(pipeline, "_SILENT_CLIP_PEAK_ABS", 2000)

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await _durable_acceptance(handler, transport)
        async with _a_stand_in_service(socket):
            await _say_a_held_turn(
                handler, transport, "nothing-made-out", _voice(1264, seconds + 0.6)[: int(32_000 * seconds)],
                capture_mode=mode,
            )
            async with asyncio.timeout(15.0):
                while not _recorded_outcomes():
                    await asyncio.sleep(0.02)

    with finalizing_runner(5.0) as scenario_runner:
        _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)

    [outcome] = [cast("dict[str, object]", outcome) for outcome in _recorded_outcomes()]
    assert outcome["status"] == "unheard"
    assert outcome.get("quiet") is quiet
