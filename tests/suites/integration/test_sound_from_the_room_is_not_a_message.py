"""Hands-free, a faint recording is the person's if the recogniser is sure of its words.

Field 2026-12-22: between two messages peaking at 22105 and 31400, a sound in the
room peaking at 1264 was transcribed, shown as the person's words and answered.
Refusing such recordings by loudness alone then lost what a person whispered
after speaking normally, and nothing told them.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.suites.integration.inference_decoder_fixture import (
    HEARD_ANY_VOICE,
    HEARD_IN_THE_ROOM,
    LONG_ROOM_TALK,
    LONG_WHISPER,
    whisper_quality,
)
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
from tests.utils.scribe_server import scribe_server
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.perception.stt import TranscriptQuality
from therapy.speech import scribe
from therapy.voice import streaming_stt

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
    """The real recogniser step, hearing words in whatever it is given, as sure of them as told."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, language: str = "pt") -> None:
        self._language = language
        self._modes: dict[str, str] = {}
        #: The confidence the last words were passed on with.
        self.passed_on: TranscriptQuality | None = None
        monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
        self.stt = pipeline.MultilingualWhisperSTTService(capture_mode_of=self._modes.get)
        monkeypatch.setattr(self.stt, "push_frame", AsyncMock())
        self._decode = AsyncMock()
        monkeypatch.setattr(self.stt, "_decode_audio", self._decode)

    def _will_hear(self, quality: TranscriptQuality, language: str) -> None:
        self._decode.side_effect = None
        self._decode.return_value = pipeline.DecodedUtterance(
            WORDS[language], language, 0.99, 1, 0, False, quality=quality,
        )

    def hears(
        self, *peaks: int, mode: Mode = "hands_free", quality: TranscriptQuality = "high",
        language: str | None = None,
    ) -> list[bool]:
        self._will_hear(quality, language or self._language)
        return [bool(asyncio.run(self.hear(peak, mode))) for peak in peaks]

    def recovers(self, peak: int, quality: TranscriptQuality) -> str:
        """The words of a recording whose first decode was refused whole, decoded once more."""
        self._will_hear(quality, self._language)
        recovered = asyncio.run(self.stt.redecode_whole_turn(pipeline.DrainedTurn(
            text="", language=self._language, audio=_voice(peak), had_rejection=True,
            client_turn_id=self._new_turn(peak, "hands_free"),
        )))
        assert isinstance(recovered, pipeline.DecodedUtterance)
        return recovered.text

    def hears_in_turn(self, peak: int, *decodes: pipeline.DecodedUtterance) -> str:
        self._decode.side_effect = decodes
        return asyncio.run(self.hear(peak))

    async def hear(self, peak: int, mode: Mode = "hands_free") -> str:
        turn = self._new_turn(peak, mode)
        self.stt._recordings_awaiting_a_decode = deque([  # pyright: ignore[reportPrivateUsage]
            pipeline._HeardRecording(turn, "live", None),  # pyright: ignore[reportPrivateUsage]
        ])
        texts: list[str] = []
        async for frame in self.stt.run_stt(_voice(peak)):
            texts.append(frame.text)
            self.passed_on = frame.quality
        return " ".join(texts)

    def _new_turn(self, peak: int, mode: Mode) -> str:
        turn = f"turn-{len(self._modes)}"
        self._modes[turn] = mode
        pipeline._note_how_loud(turn, peak, 2.0)  # pyright: ignore[reportPrivateUsage]
        return turn

    @property
    def was_told(self) -> bool:
        """Whether the last recording, had it no words, says so on the page."""
        turn = f"turn-{len(self._modes) - 1}"
        ack = pipeline._audio_turn_ack(  # pyright: ignore[reportPrivateUsage]
            turn, status="rejected", reason="unheard",
        )
        return "quiet" not in ack.message


@pytest.mark.parametrize("language", ["pt", "es", "en"])
@pytest.mark.parametrize("quality", ["high", "unknown"])
@pytest.mark.parametrize(
    "peaks",
    [(22000, 25000, 1400), (20000, 1250), (32767, 32767, 30000, 2000)],
    ids=["25-db-down", "24-db-down", "loudest-possible-then-24-db-down"],
)
def test_words_whispered_after_speaking_normally_are_heard(
    peaks: tuple[int, ...], quality: TranscriptQuality, language: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`unknown` is a recogniser that gives no confidence at all: no reason to refuse."""
    assert _Listener(monkeypatch, language).hears(*peaks, quality=quality) == [True] * len(peaks)


@pytest.mark.parametrize("language", ["pt", "es", "en"])
def test_faint_words_the_recogniser_doubts_are_not_the_persons(
    language: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, language)
    assert listener.hears(22105, 31400) == [True, True]
    for peak in (1264, 864, 1504, 1064):
        assert listener.hears(peak, quality="low") == [False]
        assert listener.was_told
    assert listener.hears(15000, 2753, quality="low") == [True, True]


#: What Whisper says of each segment: its no-speech probability and average logprob.
WHISPER_SCORES = [
    pytest.param([(0.27, -0.31)], True, id="sure"),
    pytest.param([(0.54, -0.88)], True, id="just-sure"),
    pytest.param([(0.65, -0.34)], False, id="perhaps-no-speech"),
    pytest.param([(0.28, -0.95)], False, id="unsure-of-the-words"),
    pytest.param([(0.2, -0.3), (0.2, -1.3)], True, id="unsure-of-one-part"),
    pytest.param(LONG_WHISPER, True, id="a-long-whisper-with-one-doubtful-part"),
    pytest.param(LONG_ROOM_TALK, False, id="long-room-talk-doubtful-throughout"),
    pytest.param([(0.7, -1.3)], False, id="refused-whole"),
]


@pytest.mark.parametrize(("scores", "heard"), WHISPER_SCORES)
def test_what_unsure_means_for_whisper(
    scores: Sequence[tuple[float, float]], heard: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, "en")
    listener.hears(22000, 25000)
    segments = [
        SimpleNamespace(text=WORDS["en"], no_speech_prob=no_speech, avg_logprob=logprob, compression_ratio=1.0)
        for no_speech, logprob in scores
    ]
    model = Mock()
    model.transcribe.return_value = (segments, SimpleNamespace(language="en", language_probability=0.95))
    decoded = pipeline._transcribe_utterance(  # pyright: ignore[reportPrivateUsage]
        cast("pipeline.WhisperModel", model), np.zeros(16_000, dtype=np.float32), None, 0.4,
    )
    assert listener.hears_in_turn(1400, decoded) == (" ".join([WORDS["en"]] * len(scores)) if heard else "")
    assert heard or listener.was_told


@pytest.mark.parametrize(
    ("logprobs", "heard"),
    [
        pytest.param([-0.1, -0.85, -0.3], True, id="sure"),
        pytest.param([-0.95], False, id="unsure-of-its-only-word"),
        pytest.param([-0.1, -0.95], False, id="unsure-of-one-word-of-two"),
        pytest.param([-0.1, -0.95, -0.3], True, id="unsure-of-one-word-of-three"),
        pytest.param([-0.2] * 60 + [-2.5], True, id="a-long-message-with-one-doubtful-word"),
        pytest.param([-0.2] * 20 + [-30.0], True, id="one-word-doubtful-enough-to-spoil-the-average"),
        pytest.param([-0.2] * 30 + [-0.95] * 30, False, id="a-long-message-doubtful-in-half-its-words"),
        pytest.param([None, None, None], True, id="no-scores"),
    ],
)
def test_what_unsure_means_for_scribe(
    logprobs: list[float | None], heard: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, "en")
    listener.hears(22000, 25000)
    words: list[dict[str, object]] = [
        {"text": "word", "type": "word", **({} if logprob is None else {"logprob": logprob})}
        for logprob in logprobs
    ]

    async def decode() -> pipeline.DecodedUtterance:
        async with scribe_server(reply=lambda _: (WORDS["en"], "eng"), words=words) as server:
            monkeypatch.setattr(scribe, "configured", lambda: scribe.ScribeSTT("key", url=server.url))
            decoded = await pipeline._heard_by_scribe(  # pyright: ignore[reportPrivateUsage]
                _voice(1400), None, 0.4, turn_id=None,
            )
            assert decoded is not None
            return decoded

    assert listener.hears_in_turn(1400, asyncio.run(decode())) == (WORDS["en"] if heard else "")
    assert heard or listener.was_told


@pytest.mark.parametrize("doubtful", [(False, True), (True, True)], ids=["one-window", "both-windows"])
def test_a_long_message_read_by_scribe_in_two_windows(
    doubtful: tuple[bool, bool], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scribe commits 40 s in two windows. The scores are made up: no real reply to a long whisper is recorded."""
    listener = _Listener(monkeypatch, "en")
    listener.hears(22000, 25000)
    said = iter(((WORDS["en"], doubtful[0]), ("I want to go home.", doubtful[1])))

    async def decode() -> pipeline.DecodedUtterance:
        async with scribe_server() as server:
            def reply(_: bytes) -> tuple[str, str]:
                text, unsure = next(said)
                server.words = [{"type": "word", "logprob": -1.4 if unsure else -0.2} for _ in text.split()]
                return text, "eng"

            server.reply = reply
            monkeypatch.setattr(scribe, "configured", lambda: scribe.ScribeSTT("key", url=server.url))
            decoded = await pipeline._heard_by_scribe(  # pyright: ignore[reportPrivateUsage]
                _voice(1400, seconds=40), None, 0.4, turn_id=None,
            )
            assert decoded is not None
            return decoded

    heard = listener.hears_in_turn(1400, asyncio.run(decode()))
    assert heard == ("" if all(doubtful) else f"{WORDS['en']} I want to go home.")
    assert heard or listener.was_told


@pytest.mark.parametrize("doubtful", [(True, False), (True, True)], ids=["one-piece", "both-pieces"])
def test_a_long_message_read_in_pieces_while_it_is_spoken(
    doubtful: tuple[bool, bool], monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, "en")
    listener.hears(22000, 25000)
    qualities: list[TranscriptQuality] = ["low" if unsure else "high" for unsure in doubtful]
    pieces = iter([
        pipeline.DecodedUtterance(WORDS["en"], "en", 0.99, 1, 0, False, quality=quality) for quality in qualities
    ])
    decoded = streaming_stt.read_stored_turn(
        _voice(1400, seconds=4) + bytes(32_000) + _voice(1400, seconds=4), lambda _pcm, _language: next(pieces),
    )
    assert decoded is not None
    heard = listener.hears_in_turn(1400, decoded)
    assert heard == ("" if all(doubtful) else f"{WORDS['en']} {WORDS['en']}")
    assert heard or listener.was_told


@pytest.mark.parametrize("peak", [1400, 20000], ids=["faint", "at-their-level"])
def test_words_with_one_doubtful_part_are_passed_on_as_low_confidence(
    peak: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, "en")
    listener.hears(22000, 25000)
    decoded = pipeline.DecodedUtterance(
        WORDS["en"], "en", 0.99, 2, 0, False, quality=whisper_quality(LONG_WHISPER),
    )
    assert listener.hears_in_turn(peak, decoded) == WORDS["en"]
    assert listener.passed_on == "low"


def test_doubtful_words_do_not_turn_the_conversation_to_their_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch, "pt")
    listener.hears(22105, 31400)
    assert listener.hears(1264, quality="low", language="en") == [False]
    assert listener.stt.current_language == "pt"


def test_a_faint_recording_read_again_in_the_conversations_language_is_held_to_the_same_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first decode names a language nobody here speaks and no word of it is kept."""
    listener = _Listener(monkeypatch, "pt")
    listener.hears(22105, 31400)
    foreign = pipeline.DecodedUtterance("", "km", 0.9, 1, 0, False, quality="high")
    again = pipeline.DecodedUtterance(WORDS["pt"], "pt", 1.0, 1, 0, False, quality="low")
    assert listener.hears_in_turn(1264, foreign, again) == ""
    assert listener.was_told
    assert listener.hears_in_turn(1264, foreign, replace(again, quality="high")) == WORDS["pt"]


def test_talk_in_the_room_does_not_become_the_persons_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kept because it was clear, a television is still far below the person."""
    listener = _Listener(monkeypatch)
    listener.hears(22105, 31400)
    assert listener.hears(1264, 1500, 1300, 1400, 1200) == [True] * 5
    assert listener.hears(1264, quality="low") == [False]


def test_a_second_decode_of_a_faint_recording_is_held_to_the_same_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _Listener(monkeypatch)
    listener.hears(22105, 31400)
    assert listener.recovers(1264, "low") == ""
    assert listener.recovers(1264, "high") == WORDS["pt"]
    assert listener.recovers(15000, "low") == WORDS["pt"]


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
    """Never 24 dB below their own latest messages, so not even doubted words are refused."""
    assert _Listener(monkeypatch, language).hears(*peaks, quality="low") == [True] * len(peaks)


def test_push_to_talk_is_heard_at_any_level(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = _Listener(monkeypatch)
    assert listener.hears(22105, 31400, 1264, 400, mode="manual", quality="low") == [True] * 4


def test_the_persons_level_is_learnt_from_push_to_talk_too(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = _Listener(monkeypatch)
    listener.hears(22105, 31400, mode="manual")
    assert listener.hears(1264, quality="low") == [False]


def test_an_old_level_does_not_shut_the_person_out(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = _Listener(monkeypatch)
    listener.hears(31400, 31400)
    assert listener.hears(1264, quality="low") == [False]
    monkeypatch.setattr(pipeline, "_OWN_LEVEL_KEPT_S", 0.0)
    assert listener.hears(1264, quality="low") == [True]


def _is_answered(turn_id: str) -> bool:
    """Whether a reply was shown to this message, alone or with the one before it."""
    replies = cast("list[dict[str, object]]", _recorded_assistant_transcripts())
    return any(turn_id in cast("list[str]", reply.get("reply_to_voice_turn_ids") or []) for reply in replies)


def _two_messages_then_a_faint_recording(
    monkeypatch: pytest.MonkeyPatch, *, peak: int, answered_first: bool, room_sound: str | None = None,
    seconds: float = 2.0,
) -> None:
    socket, log = _a_stand_in_recogniser(
        monkeypatch, warm_horizon_s=30.0, decoder="create_any_voice_decoder",
    )

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await _durable_acceptance(handler, transport)
        async with _a_stand_in_service(socket):
            for count, loud in enumerate((22105, 31400), 1):
                await _say_a_held_turn(
                    handler, transport, f"said-{count}", _voice(loud), capture_mode="hands_free",
                )
                if count == 2 and not answered_first:
                    break
                assert await _await_user_turns_settled(count, timeout=15.0) == count
                async with asyncio.timeout(15.0):
                    while len(_recorded_assistant_transcripts()) < count:
                        await asyncio.sleep(0.02)
            async with asyncio.timeout(15.0):
                while not log.exists() or len(log.read_text().splitlines()) < 2:
                    await asyncio.sleep(0.02)
            if room_sound is not None:
                log.with_suffix(".room-sound").write_text(room_sound)
            await _say_a_held_turn(
                handler, transport, "faint", _voice(peak, seconds), capture_mode="hands_free",
            )
            async with asyncio.timeout(15.0):
                while not (_is_answered("faint") or _recorded_outcomes() and _is_answered("said-2")):
                    await asyncio.sleep(0.02)
            await asyncio.sleep(1.0)

    with finalizing_runner(5.0) as scenario_runner:
        _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)


@pytest.mark.usefixtures("fixed_session_artifacts", "data_dir")
@pytest.mark.parametrize("answered_first", [True, False], ids=["after-the-reply", "before-the-reply"])
def test_a_whisper_after_two_messages_is_kept_and_answered(
    answered_first: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _two_messages_then_a_faint_recording(
        monkeypatch, peak=1400, answered_first=answered_first,
    )
    assert _stored_user_turn_texts() == [HEARD_ANY_VOICE] * 3
    assert _is_answered("faint")
    assert _recorded_outcomes() == []


@pytest.mark.usefixtures("fixed_session_artifacts", "data_dir")
def test_a_long_whisper_with_one_doubtful_part_is_kept_whole_and_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _two_messages_then_a_faint_recording(
        monkeypatch, peak=1400, answered_first=True, room_sound="whisper", seconds=45.0,
    )
    assert _stored_user_turn_texts() == [HEARD_ANY_VOICE] * 2 + [f"{HEARD_ANY_VOICE} {HEARD_ANY_VOICE}"]
    assert _is_answered("faint")
    assert _recorded_outcomes() == []


@pytest.mark.usefixtures("fixed_session_artifacts", "data_dir")
@pytest.mark.parametrize("answered_first", [True, False], ids=["after-the-reply", "before-the-reply"])
@pytest.mark.parametrize("room_sound", ["doubted", "refused", "room-talk"])
def test_sound_from_the_room_is_neither_kept_nor_answered(
    room_sound: str, answered_first: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The field sequence through the whole conversation: two messages, two answers."""
    _two_messages_then_a_faint_recording(
        monkeypatch, peak=1264, answered_first=answered_first, room_sound=room_sound,
    )
    assert _stored_user_turn_texts() == [HEARD_ANY_VOICE] * 2
    assert HEARD_IN_THE_ROOM not in str(_recorded_assistant_transcripts())
    assert len(_recorded_assistant_transcripts()) == 2
    [outcome] = [cast("dict[str, object]", outcome) for outcome in _recorded_outcomes()]
    assert (outcome["turn_id"], outcome["status"]) == ("faint", "unheard")
    assert "quiet" not in outcome, "words were thrown away and nobody was told"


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
