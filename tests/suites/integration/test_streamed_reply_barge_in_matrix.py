"""The owner talking over a reply at each point of its life, through `run_bot`.

Each cell runs the whole test-mode pipeline with Pipecat's own output writing audio
as fast as it plays, and reads what the owner gets: when the voice stops, what was
voiced, what is stored, and what the model is told next. The oracle is the same
moment, by heard time, with streaming off.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import test_streaming_reply_pipeline as streaming
from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore

pytestmark = pytest.mark.integration

S1: Final = streaming.S1
S2: Final = streaming.S2
S3: Final = " What feels most pressing right now, and what would help you feel a little steadier tonight?"
WHOLE: Final = (S1 + S2 + S3).strip()
_S2_REST: Final = streaming._S2_REST  # pyright: ignore[reportPrivateUsage]
_S3_HEAD: Final = " What"
_TYPED: Final = "Actually, can I ask something else?"


@dataclass
class _Outcome:
    played_at_barge_ms: int = 0
    played_settled_ms: int = 0
    voiced_at_barge: list[str] = field(default_factory=list[str])
    voiced_settled: list[str] = field(default_factory=list[str])
    told_assistant: list[str] = field(default_factory=list[str])
    told_notes: list[str] = field(default_factory=list[str])
    stored: list[tuple[str, str | None, bool]] = field(default_factory=list[tuple[str, str | None, bool]])
    intake: str | None = None
    shown: list[str] = field(default_factory=list[str])
    handled_at_once: bool = False
    told_users: int = 0


def _spoken(text: str) -> int:
    return streaming._spoken_ms(text)  # pyright: ignore[reportPrivateUsage]


def _played() -> int:
    return streaming._played_ms()  # pyright: ignore[reportPrivateUsage]


async def _until(condition: Any, what: str, within_s: float = 15.0) -> None:
    await scenario._until(condition, what, within_s)  # pyright: ignore[reportPrivateUsage]


def _spoken_samples(text: str) -> np.ndarray[Any, np.dtype[np.float32]]:
    """What the inference service answers Kokoro with: never silent, keyed by the words,
    as long as they take to say."""
    digest = hashlib.sha256(text.strip().encode()).digest()
    values = np.array([0.05 + (byte % 64) / 256 for byte in digest], dtype=np.float32)
    return np.resize(values, len(streaming._spoken_pcm(text.strip())) // 2)  # pyright: ignore[reportPrivateUsage]


def _run_cell(
    monkeypatch: pytest.MonkeyPatch, mode: str, capture: str, source: str, window: str,
    *, provider: str | None = None, data_dir: Path | None = None,
) -> _Outcome:
    streamed = mode != "off"
    production = None
    if provider is not None:
        assert data_dir is not None
        monkeypatch.setattr(streaming, "_samples_for", _spoken_samples)
        production = streaming._real_voice(monkeypatch, data_dir, provider)  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    turn = f"first-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    second = asyncio.Event()
    next_reply = asyncio.Event()
    outcome = _Outcome()
    holds: dict[str, Any] = {}
    stopped = asyncio.Event()
    interrupted = asyncio.Event()
    resume_audio = asyncio.Event()
    bound = asyncio.Event()
    output_type = streaming._PacedOutput  # pyright: ignore[reportPrivateUsage]
    write_audio = output_type.write_audio_frame
    presence_process = pipeline.PresenceRelay.process_frame
    process_output = output_type.process_frame
    whole_ms = _spoken(WHOLE)
    s1, s2 = _spoken(S1), _spoken(S2)
    heard_point = {
        "s1_playing": 1500,
        "gap_short": s1,
        "gap_long": s1,
        "s2_playing": s1 + 1500,
        "final_commit": s1 + 1500,
        "committed_tail": s1 + s2,
        "bound_last_playing": s1 + s2 + 1500,
        "playout_finished": whole_ms,
    }.get(window)

    async def write_audio_frame(self: Any, frame: Frame) -> bool:
        if heard_point is not None and isinstance(frame, TTSAudioRawFrame) and self.played_ms() >= heard_point:
            await resume_audio.wait()
        return await write_audio(self, frame)

    async def observe_presence(
        self: pipeline.PresenceRelay, frame: Frame, direction: FrameDirection,
    ) -> None:
        await presence_process(self, frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame) and not self.bot_speaking:
            stopped.set()

    async def process_output_frame(self: Any, frame: Frame, direction: FrameDirection) -> None:
        await process_output(self, frame, direction)
        if isinstance(frame, InterruptionFrame):
            interrupted.set()

    monkeypatch.setattr(output_type, "write_audio_frame", write_audio_frame)
    monkeypatch.setattr(pipeline.PresenceRelay, "process_frame", observe_presence)
    monkeypatch.setattr(output_type, "process_frame", process_output_frame)

    if streamed and window in ("bound_last_playing", "playout_finished"):
        bind = pipeline.AssistantVoiceArchiver._bind  # pyright: ignore[reportPrivateUsage]

        async def bind_turn(self: Any, frame: Any) -> None:
            await bind(self, frame)
            bound.set()

        monkeypatch.setattr(pipeline.AssistantVoiceArchiver, "_bind", bind_turn)

    if window in _RESERVING and streamed:
        called_off = asyncio.Event()
        cancel_reservation = pipeline.BotTextRelay.cancel_pending_reservation

        def cancel_pending_reservation(self: pipeline.BotTextRelay) -> bool:
            cancelled = cancel_reservation(self)
            if cancelled:
                called_off.set()
            return cancelled

        monkeypatch.setattr(pipeline.BotTextRelay, "cancel_pending_reservation", cancel_pending_reservation)
        holds["called_off"] = called_off

    if window in ("reserving", "reserving_late") and streamed:
        entered, release = threading.Event(), threading.Event()
        real_reserve = pipeline.MemoryStoreReplyStreams.reserve

        def reserve(self: pipeline.MemoryStoreReplyStreams, *args: Any) -> object:
            if entered.is_set():
                return real_reserve(self, *args)
            # reserving_late: the store has checked `cancelled` and reserved when the
            # owner's input lands.
            reserved = real_reserve(self, *args) if window == "reserving_late" else None
            entered.set()
            assert release.wait(15.0)
            return reserved if window == "reserving_late" else real_reserve(self, *args)

        monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "reserve", reserve)
        holds["reserve"] = (entered, release)

    if window == "reserved_unseen" and streamed:
        entered, release = threading.Event(), threading.Event()
        real_reserve_stream = pipeline.BotTextRelay._reserve_stream  # pyright: ignore[reportPrivateUsage]

        def reserve_stream(self: pipeline.BotTextRelay, *args: Any) -> object:
            # Reserved, and checked for a call-off on its store thread, before the
            # owner's input lands; the relay has not yet seen what it returned.
            reserved = real_reserve_stream(self, *args)
            if not entered.is_set():
                entered.set()
                assert release.wait(15.0)
            return reserved

        monkeypatch.setattr(pipeline.BotTextRelay, "_reserve_stream", reserve_stream)
        holds["reserve"] = (entered, release)

    if streamed and window in ("final_commit", "synthesizing_written"):
        entered_f, release_f = threading.Event(), threading.Event()
        real_finalize = pipeline.MemoryStoreReplyStreams.finalize

        def finalize(self: pipeline.MemoryStoreReplyStreams, stream: Any, **kwargs: Any) -> object:
            if kwargs.get("interrupted_reason") is not None or entered_f.is_set():
                return real_finalize(self, stream, **kwargs)
            if window == "synthesizing_written":
                persisted = real_finalize(self, stream, **kwargs)
                entered_f.set()
                assert release_f.wait(15.0)
                return persisted
            entered_f.set()
            assert release_f.wait(15.0)
            return real_finalize(self, stream, **kwargs)

        monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "finalize", finalize)
        holds["finalize"] = (entered_f, release_f)

    if streamed and window == "synthesizing_written" and source in ("audio_turn", "user_speaking"):
        at_relay = asyncio.Event()
        handed_on = asyncio.Event()
        relay_process = pipeline.BotTextRelay.process_frame
        hand_on_stream = pipeline.BotTextRelay._hand_on_stream  # pyright: ignore[reportPrivateUsage]

        async def receive_at_relay(self: Any, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, pipeline._BargeInInterruptionFrame):  # pyright: ignore[reportPrivateUsage]
                at_relay.set()
                await handed_on.wait()
            await relay_process(self, frame, direction)

        async def hand_on(self: Any, *args: Any) -> None:
            await hand_on_stream(self, *args)
            handed_on.set()

        monkeypatch.setattr(pipeline.BotTextRelay, "process_frame", receive_at_relay)
        monkeypatch.setattr(pipeline.BotTextRelay, "_hand_on_stream", hand_on)
        holds["barge_at_relay"] = at_relay

    held_text = {
        "synthesizing": S1.strip() if streamed else WHOLE,
        "synthesizing_written": S1.strip() if streamed else WHOLE,
        "committed_tail": S3.strip(),
    }.get(window)
    if held_text is not None and (streamed or window in _AT_THE_VOICE):
        at_voice, let_go = asyncio.Event(), asyncio.Event()
        real = streaming._StreamingTestTTS.process_frame  # pyright: ignore[reportPrivateUsage]

        async def process_frame(self: Any, frame: Frame, direction: FrameDirection) -> None:
            if (
                isinstance(frame, LLMTextFrame) and frame.text.strip() == held_text
                and not at_voice.is_set()
            ):
                at_voice.set()
                await let_go.wait()
            await real(self, frame, direction)

        monkeypatch.setattr(streaming._StreamingTestTTS, "process_frame", process_frame)  # pyright: ignore[reportPrivateUsage]
        holds["voice"] = (at_voice, let_go)

    async def talk_over(scene: Any) -> None:
        if source == "typed":
            await scene.handler(scene.transport, {"type": "user_text", "text": _TYPED}, "test-client")
        elif source == "replay":
            await scene.handler(scene.transport, {
                "type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000,
                "turn_id": later, "capture_mode": capture, "live": False,
            }, "test-client")
        else:
            await streaming._talk_over(scene, later, source)  # pyright: ignore[reportPrivateUsage]

    def voiced(scene: Any) -> list[str]:
        if production is not None:
            return production.requests()
        return list(streaming._voice(scene).voiced) if scene.voice else []  # pyright: ignore[reportPrivateUsage]

    async def reach_window(scene: Any) -> None:
        if window in _UNVOICED:
            if streamed and window in _RESERVING:
                await _until(holds["reserve"][0].is_set, "the reservation under way")
            else:
                await _until(lambda: bool(scene.requests), "the request")
            return
        if window in _AT_THE_VOICE:
            if not streamed or window == "synthesizing_written":
                scene.gate.set()
                second.set()
            await _until(holds["voice"][0].is_set, "the first words at the voice")
            if streamed and window == "synthesizing_written":
                await _until(holds["finalize"][0].is_set, "the whole reply committed")
                if "barge_at_relay" not in holds:
                    holds["finalize"][1].set()
            elif not streamed:
                await _until(lambda: bool(streaming._stored_assistant(turn)), "committed")  # pyright: ignore[reportPrivateUsage]
            return
        assert heard_point is not None
        if not streamed:
            scene.gate.set()
            second.set()
        elif window not in ("s1_playing", "gap_short", "gap_long"):
            await _until(lambda: _played() >= s1, "S1 played")
            await _until(stopped.is_set, "presence stopped between segments")
            stopped.clear()
            scene.gate.set()
            if window != "s2_playing":
                second.set()
            if window == "final_commit":
                await _until(holds["finalize"][0].is_set, "the commit under way")
            if window == "committed_tail":
                await _until(holds["voice"][0].is_set, "S3 at the voice")
            if window in ("bound_last_playing", "playout_finished"):
                await _until(bound.is_set, "the committed reply bound to its voice")
        await _until(lambda point=heard_point: _played() >= point, f"{heard_point} ms played")
        if window in ("gap_long", "playout_finished") and (streamed or window == "playout_finished"):
            await _until(stopped.is_set, "the output stopped speaking")
        elif streamed and window == "gap_short":
            await asyncio.sleep(0.6)
        elif streamed and window == "committed_tail":
            await asyncio.sleep(_LAG_MS / 1000)

    def release_all(scene: Any) -> None:
        if scene.opening is not None:
            scene.opening.set()
        for name in ("reserve", "finalize"):
            if name in holds:
                holds[name][1].set()
        if "voice" in holds:
            holds["voice"][1].set()
        scene.gate.set()
        second.set()

    async def script(scene: Any) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode=capture,
        )
        await reach_window(scene)
        speaking = asyncio.create_task(talk_over(scene))
        outcome.played_at_barge_ms = _played()
        outcome.voiced_at_barge = voiced(scene)
        try:
            if source != "typed":
                await asyncio.wait_for(asyncio.shield(speaking), timeout=15)
                outcome.handled_at_once = True
                resume_audio.set()
            if source != "replay" and "called_off" in holds:
                await _until(holds["called_off"].is_set, "the opening called off")
                holds["reserve"][1].set()
            if source == "typed" and (window in _UNVOICED or (streamed and window in _RELEASED)):
                await _until(lambda: len(scene.requests) >= 2, "the typed turn taking the reply over")
            elif source in ("audio_turn", "user_speaking"):
                if "barge_at_relay" in holds:
                    await _until(holds["barge_at_relay"].is_set, "the barge-in reached the relay")
                    holds["finalize"][1].set()
                if window not in _UNVOICED and window != "playout_finished" and (
                    streamed or window not in _AT_THE_VOICE or source == "user_speaking"
                ):
                    await _until(interrupted.is_set, "the interruption reached the output")
                if streamed and window in _RELEASED:
                    await _until(lambda: bool(streaming._stored_assistant(turn)), "the cut committed")  # pyright: ignore[reportPrivateUsage]
        finally:
            release_all(scene)
            resume_audio.set()
        await speaking
        if source == "user_speaking":
            await asyncio.sleep(pipeline.USER_FLOOR_CONFIRMED_S)
        if source == "typed" or (not streamed and source == "audio_turn" and window in _AT_THE_VOICE):
            if window not in _UNVOICED and window != "playout_finished" and (
                not streamed or window not in ("gap_short", "gap_long")
            ):
                await _until(lambda: _played() >= outcome.played_at_barge_ms + 500, "the owed audio played")
        outcome.played_settled_ms = _played()
        outcome.voiced_settled = voiced(scene)
        if source == "typed":
            await _until(lambda: len(scene.requests) >= 2, "the next request", 20.0)
            request = scene.requests[1]
        else:
            request = await streaming._finish_recording(scene, later, "audio_turn" if source == "replay" else source)  # pyright: ignore[reportPrivateUsage]
        outcome.told_assistant = streaming._told(request, "assistant")  # pyright: ignore[reportPrivateUsage]
        outcome.told_users = len(streaming._told(request, "user"))  # pyright: ignore[reportPrivateUsage]
        outcome.told_notes = [
            note for note in streaming._told(request, "system")  # pyright: ignore[reportPrivateUsage]
            if note in streaming._CUT_OFF_NOTES  # pyright: ignore[reportPrivateUsage]
        ]
        if source == "replay":
            await _until(lambda: bool(streaming._stored_assistant(turn)), "the first reply stored")  # pyright: ignore[reportPrivateUsage]
            [first, *_] = streaming._stored_assistant(turn)  # pyright: ignore[reportPrivateUsage]
            assert (first["text"], first["interrupted_reason"]) == (WHOLE, None)
            await _until(lambda: _played() >= whole_ms, "the first reply played in full", 20.0)
            assert " ".join(" ".join(voiced(scene)).split()) == WHOLE
            assert _played() == whole_ms

        first_replies = [row["text"] for row in streaming._stored_assistant(turn)]  # pyright: ignore[reportPrivateUsage]
        assert len(first_replies) == len(set(first_replies)), first_replies
        next_reply.set()
        await _until(
            lambda: any(
                row["text"] == streaming._LATER_REPLY  # pyright: ignore[reportPrivateUsage]
                for row in streaming._stored_assistant(turn)  # pyright: ignore[reportPrivateUsage]
            ),
            "the next answer stored",
        )
        await _until(
            lambda: any(
                cast(Mapping[str, object], row).get("text") == streaming._LATER_REPLY  # pyright: ignore[reportPrivateUsage]
                for row in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
            ),
            "the next answer shown",
        )

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script,
        words=[S1 + streaming._S2_HEAD, _S2_REST + _S3_HEAD, second, S3.removeprefix(_S3_HEAD)],  # pyright: ignore[reportPrivateUsage]
        later_words=[streaming._LATER_REPLY], later_gate=next_reply, paced=True,  # pyright: ignore[reportPrivateUsage]
        hold_opening=window == "before_release",
        voice=None if production is None else production.service,
    )
    store = MemoryStore()
    for row in streaming._stored_assistant(turn):  # pyright: ignore[reportPrivateUsage]
        [audio] = streaming._rows(store, "SELECT audio_path FROM turns WHERE id = ?", (row["id"],))  # pyright: ignore[reportPrivateUsage]
        outcome.stored.append((row["text"], row["interrupted_reason"], audio["audio_path"] is not None))
    intake = store.voice_intake(turn, include_pcm=False)
    outcome.intake = None if intake is None else intake.state
    outcome.shown = [
        str(cast(Mapping[str, object], m).get("text"))
        for m in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
    ]
    return outcome


_WINDOWS: Final = (
    "before_release", "reserving", "reserving_late", "reserved_unseen", "synthesizing",
    "synthesizing_written", "s1_playing", "gap_short", "gap_long",
    "s2_playing", "final_commit", "committed_tail", "bound_last_playing", "playout_finished",
)
_SOURCES: Final = ("audio_turn", "user_speaking", "typed", "replay")
#: `ptt` streams only push to talk, `on` hands-free too; each beside its oracle.
_MODES: Final = (("off", "manual"), ("ptt", "manual"), ("off", "hands_free"), ("on", "hands_free"))
#: Nothing of the reply reached the voice yet, in any mode.
#: The owner's input lands while the opening is reserved: before the store checks for a
#: call-off, inside its reservation, or after it but before the relay sees the result.
_RESERVING: Final = frozenset({"reserving", "reserving_late", "reserved_unseen"})
_UNVOICED: Final = frozenset({"before_release", *_RESERVING})
#: The opening is held at the voice, its model still writing or, `synthesizing_written`,
#: done and the reply committed.
_AT_THE_VOICE: Final = frozenset({"synthesizing", "synthesizing_written"})
#: The words a streamed reply had released, while its model still wrote.
_RELEASED: Final = {
    "synthesizing": S1.strip(), "s1_playing": S1.strip(), "gap_short": S1.strip(),
    "gap_long": S1.strip(), "s2_playing": (S1 + S2).strip(),
}
#: The words of the segments a streamed reply's output had finished playing at the
#: barge-in: credited whole, as heard.
_PLAYED_WHOLE: Final = {
    "gap_short": len(S1.split()), "gap_long": len(S1.split()), "s2_playing": len(S1.split()),
    "final_commit": len(S1.split()), "committed_tail": len((S1 + S2).split()),
    "bound_last_playing": len((S1 + S2).split()),
}
#: One chunk of Pipecat's output, already being written when the barge-in lands.
_IN_FLIGHT_MS: Final = 40
_LAG_MS: Final = pipeline._BARGE_IN_PLAYOUT_LAG_MS  # pyright: ignore[reportPrivateUsage]

#: Where a streamed cell legitimately differs from its flag-off oracle, and why.
EXCEPTIONS: Final = {
    "heard words": (
        "Flag off reads the words heard off the bot's time speaking, at 400 ms a word "
        "less 300 ms of playout; a streamed reply counts each segment its output finished, "
        "so it credits at least those segments whole and never more than was played."
    ),
    "stored words": (
        "Cut before its model finished, a streamed reply is stored as the words it "
        "released, marked barge_in, or interrupted when a typed message took the turn; "
        "flag off holds the whole reply by then."
    ),
    "kept audio": (
        "Flag off synthesizes the whole reply before it plays, so its archived voice "
        "survives a later barge-in; a streamed reply cut before its last segment was "
        "synthesized has no whole voice to keep."
    ),
    "new recording over a reply not yet audible": (
        "Flag off lets a new recording start over a reply whose whole voice is still "
        "being synthesized and plays it on. A replayed recording never cuts either mode. A streamed "
        "reply whose opening is at the voice is still being written, and is cut."
    ),
    "typed over a released opening": (
        "A typed message never stops a voice already given its words: a streamed reply "
        "hands its first sentences to the voice while the model writes, so they play on "
        "where flag off has nothing voiced yet. The rest of the streamed reply is dropped."
    ),
}


def _check_voice_barge_in(mode: str, source: str, window: str, outcome: _Outcome) -> None:
    streamed = mode != "off"
    assert outcome.handled_at_once
    first = [row for row in outcome.stored if row[0] != streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]
    if not streamed and source == "audio_turn" and window in _AT_THE_VOICE:
        # EXCEPTIONS["new recording over a reply not yet audible"]: it plays on, whole,
        # and is not in the context while it does.
        assert outcome.played_settled_ms - outcome.played_at_barge_ms >= 500
        assert (outcome.told_assistant, outcome.told_notes) == ([], [])
        assert first == [(WHOLE, None, True)]
        return
    # The voice stops at once, and nothing more of the reply, nor any answer, is
    # voiced over the owner.
    assert outcome.played_settled_ms - outcome.played_at_barge_ms <= _IN_FLIGHT_MS
    assert outcome.voiced_settled == outcome.voiced_at_barge
    said, notes = outcome.told_assistant, outcome.told_notes
    if window in _UNVOICED:
        # Held for the floor and answered with what the owner says next.
        assert (said, notes, outcome.told_users, first) == ([], [], 2, [])
        return
    if window == "playout_finished":
        assert (said, notes) == ([WHOLE], [])
    else:
        lag = 0 if streamed and window in ("gap_short", "gap_long", "committed_tail") else _LAG_MS
        heard_ms = outcome.played_at_barge_ms - lag
        if heard_ms < pipeline._BARGE_IN_UNHEARD_MS:  # pyright: ignore[reportPrivateUsage]
            assert (said, notes) == ([], [pipeline._UNHEARD_CUT_OFF_NOTE])  # pyright: ignore[reportPrivateUsage]
        else:
            barely = heard_ms < pipeline._BARGE_IN_BARELY_HEARD_MS  # pyright: ignore[reportPrivateUsage]
            marker = " [cut off as user kept talking]" if barely else " [interrupted by user]"
            [told] = said
            assert told.endswith(marker), told
            words = told.removesuffix(marker).split()
            assert words == WHOLE.split()[: len(words)]
            # EXCEPTIONS["heard words"]: within what flag off credits for this heard
            # time and what was played; streamed, every segment heard whole.
            by_time = max(1, heard_ms // pipeline._BARGE_IN_MS_PER_WORD)  # pyright: ignore[reportPrivateUsage]
            played_words = outcome.played_at_barge_ms // streaming._SPOKEN_MS_PER_WORD  # pyright: ignore[reportPrivateUsage]
            if streamed:
                heard_words = max(1, heard_ms // streaming._SPOKEN_MS_PER_WORD)  # pyright: ignore[reportPrivateUsage]
                assert max(by_time - 1, _PLAYED_WHOLE.get(window, 1)) <= len(words) <= heard_words, told
            else:
                assert by_time - 1 <= len(words) <= played_words + 1, told
            assert notes == ([pipeline._BARELY_HEARD_CUT_OFF_NOTE] if barely else [])  # pyright: ignore[reportPrivateUsage]
    # EXCEPTIONS["stored words"], EXCEPTIONS["kept audio"].
    cut_early = streamed and window in _RELEASED
    text = _RELEASED[window] if cut_early else WHOLE
    kept = (
        window in ("bound_last_playing", "playout_finished") if streamed
        else window not in _AT_THE_VOICE
    )
    assert first == [(text, "barge_in" if cut_early else None, kept)]
    assert outcome.intake == "completed"
    assert outcome.shown.count(text) == 1


def _check_typed(mode: str, window: str, outcome: _Outcome) -> None:
    streamed = mode != "off"
    first = [row for row in outcome.stored if row[0] != streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]
    # The typed turn is answered at once, its request carrying both of the owner's
    # turns; the reply still being voiced is not in it yet, as with flag off.
    assert outcome.told_users == 2
    assert outcome.told_notes == []
    assert outcome.told_assistant == ([WHOLE] if window == "playout_finished" else [])
    if window in _UNVOICED:
        # Taken over by the typed turn: none of it voiced, nothing of it stored.
        assert outcome.voiced_settled in ([], [streaming._LATER_REPLY])  # pyright: ignore[reportPrivateUsage]
        assert first == []
        return
    # Typing never stops a voice: one still playing, or owed, plays on.
    owed = window != "playout_finished" and not (streamed and window in ("gap_short", "gap_long"))
    if owed:
        assert outcome.played_settled_ms - outcome.played_at_barge_ms >= 500
    cut_early = streamed and window in _RELEASED
    text = _RELEASED[window] if cut_early else WHOLE
    # EXCEPTIONS["typed over a released opening"], EXCEPTIONS["stored words"].
    assert first == [(text, "interrupted" if cut_early else None, not cut_early)]
    assert outcome.intake == "completed"
    assert outcome.shown.count(text) == 1


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("source", _SOURCES)
@pytest.mark.parametrize(("mode", "capture"), _MODES)
def test_the_owner_talking_over_a_reply_at_any_point_gets_what_flag_off_gives(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, source: str,
    window: str,
) -> None:
    """Flag-off windows are reached by the same heard time: a reply held whole has no
    reservation, gap or separate commit, so those cells barge in where the streamed one
    has heard as much. Reddening values: a bound streamed reply talked over in its last
    segment told whole, its voice playing on (`_on_air` never set for it); the voice
    playing on while a commit is in the store; a reply called off while reserving
    answered over the owner; a typed turn followed by the opening it took over."""
    del data_dir
    outcome = _run_cell(monkeypatch, mode, capture, source, window)
    assert sum(row[0] == streaming._LATER_REPLY for row in outcome.stored) == 1  # pyright: ignore[reportPrivateUsage]
    assert outcome.shown.count(streaming._LATER_REPLY) == 1  # pyright: ignore[reportPrivateUsage]
    if source == "replay":
        assert outcome.stored[0] == (WHOLE, None, True)
        assert outcome.told_notes == []
        assert outcome.shown.count(WHOLE) == 1
    elif source == "typed":
        _check_typed(mode, window, outcome)
    else:
        _check_voice_barge_in(mode, source, window, outcome)


#: The windows whose course turns on the voice: when each segment is asked for, which
#: ElevenLabs paces by the audio still to play, and when the last one stops.
_VOICE_WINDOWS: Final = ("s1_playing", "gap_long", "s2_playing", "bound_last_playing", "playout_finished")


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("window", _VOICE_WINDOWS)
@pytest.mark.parametrize("source", ["audio_turn", "user_speaking"])
@pytest.mark.parametrize("mode", ["off", "ptt"])
@pytest.mark.parametrize("provider", ["kokoro", "elevenlabs"])
def test_the_owner_talking_over_a_reply_through_each_production_voice_gets_what_flag_off_gives(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, provider: str, mode: str, source: str,
    window: str,
) -> None:
    """The same cells through `_SharedVoiceKokoroTTSService`, delegated Kokoro and paced
    ElevenLabs, where the voice announces each sentence ahead of its audio. Windows
    held at the test voice (synthesizing, committed_tail) and in the store (reserving,
    final_commit) do not depend on the provider and run above. Reddening value: the
    sentence a voice announces counted as played, so a segment is credited whole as it
    starts."""
    outcome = _run_cell(monkeypatch, mode, "manual", source, window, provider=provider, data_dir=data_dir)
    _check_voice_barge_in(mode, source, window, outcome)
