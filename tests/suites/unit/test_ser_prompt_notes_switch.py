"""Shadow-only SER prompt-note switch (THERAPY_SER_PROMPT_NOTES).

Verifies that setting THERAPY_SER_PROMPT_NOTES=0 (false/no/off) suppresses both
same-turn voice-tone notes and late-carryover notes from reaching the LLM prompt
while keeping SER analysis and raw SQLite reading persistence intact.
"""

from __future__ import annotations

import asyncio
import copy
import threading
from collections.abc import Callable, Mapping
from typing import cast

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from tests.utils.fake_ser import FakeAnalyser, ser_record
from therapy.integrations.pipecat.pipeline import (
    PersistedVoiceTurn,
    UserTurnAssembler,
    UserTurnBuffer,
)
from therapy.memory.store import EmotionAnchor, EmotionRecording
from therapy.perception.ser_adapter import EmotionReadings, Reading
from therapy.perception.ser_switch import (
    PROMPT_NOTES_SWITCH,
    emotion_prompt_notes_enabled,
)

pytestmark = pytest.mark.unit

ONE_SECOND = b"\x10\x00" * 16_000


def _recording(turn_id: str, digest_char: str = "a") -> EmotionRecording:
    return EmotionRecording(
        "sess-ser", turn_id, "original", f"claim-{turn_id}", 16_000, 16_000, digest_char * 64
    )


def _store_sink() -> tuple[list[tuple[int, dict[str, object]]], Callable[[int | EmotionAnchor, dict[str, object]], None]]:
    rows: list[tuple[int, dict[str, object]]] = []

    def store(anchor: int | EmotionAnchor, record: dict[str, object]) -> None:
        tid = anchor.turn_id if isinstance(anchor, EmotionAnchor) else anchor
        rows.append((tid, copy.deepcopy(record)))

    return rows, store


def _run_assembler_turn(
    monkeypatch: pytest.MonkeyPatch,
    readings: EmotionReadings,
    *,
    turn_id: int,
    client_turn_id: str,
    words: str,
    recording: EmotionRecording,
    emotion_notes: Callable[[], bool] | None = None,
) -> tuple[list[Mapping[str, object]], tuple[EmotionAnchor, ...]]:
    buffer = UserTurnBuffer()
    buffer.add_text(words, "en", client_turn_id)

    def persist(
        audio: bytes,
        text: str,
        language: str,
        cid: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn:
        del audio, language, claim_token
        return PersistedVoiceTurn(
            id=turn_id,
            session_id="sess-ser",
            emotion_recording=recording,
            emotion_anchor=EmotionAnchor(
                turn_id, "sess-ser", "ts", cid or client_turn_id, "original", text, recording
            ),
        )

    assembler = UserTurnAssembler(
        buffer,
        persist_client_turn=persist,
        emotion=readings,
        emotion_notes=emotion_notes,
    )
    forwarded: list[LLMContextFrame] = []

    async def collect(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        del direction
        if isinstance(frame, LLMContextFrame):
            forwarded.append(frame)

    monkeypatch.setattr(assembler, "push_frame", collect)
    history = [{"role": "system", "content": "clinical prompt"}]
    asyncio.run(
        assembler.process_frame(
            LLMContextFrame(context=LLMContext(messages=copy.deepcopy(history))),  # type: ignore[arg-type]
            FrameDirection.DOWNSTREAM,
        )
    )
    [frame] = forwarded
    messages = [cast(Mapping[str, object], m) for m in frame.context.get_messages()]
    anchors = cast(tuple[EmotionAnchor, ...], tuple(getattr(frame, "emotion_anchors", ())))
    return messages, anchors


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, True),
        ("", True),
        ("1", True),
        ("true", True),
        ("YES", True),
        ("on", True),
        ("0", False),
        ("false", False),
        ("FALSE", False),
        ("no", False),
        ("off", False),
        ("  off  ", False),
    ],
)
def test_prompt_notes_switch_parsing(raw: str | None, expected: bool) -> None:
    env: dict[str, str] = {} if raw is None else {PROMPT_NOTES_SWITCH: raw}
    assert emotion_prompt_notes_enabled(env) is expected


def test_same_turn_note_suppressed_while_raw_reading_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROMPT_NOTES_SWITCH, "0")
    stored, sink = _store_sink()
    rec = _recording("turn-1", "a")
    readings = EmotionReadings(FakeAnalyser(["ok"]), sink)
    try:
        readings.start(rec, ONE_SECOND)
        assert readings.wait_idle(5)
        messages, anchors = _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=10,
            client_turn_id="turn-1",
            words="I had a quiet morning.",
            recording=rec,
        )
        assert readings.wait_idle(5)
    finally:
        readings.close()

    assert [m["role"] for m in messages] == ["system", "user"]
    assert all("Voice-tone estimate" not in str(m["content"]) for m in messages)
    assert anchors == ()
    assert stored == [(10, ser_record("ok", duration_s=1.0))]
    assert readings.counts().get("boundary.ok") == 1


def test_same_turn_note_still_injected_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROMPT_NOTES_SWITCH, raising=False)
    stored, sink = _store_sink()
    rec = _recording("turn-1", "a")
    readings = EmotionReadings(FakeAnalyser(["ok"]), sink)
    try:
        readings.start(rec, ONE_SECOND)
        assert readings.wait_idle(5)
        messages, _ = _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=11,
            client_turn_id="turn-1",
            words="Hello again.",
            recording=rec,
        )
        assert readings.wait_idle(5)
    finally:
        readings.close()

    assert [m["role"] for m in messages] == ["system", "system", "user"]
    assert "Voice-tone estimate" in str(messages[1]["content"])
    assert stored == [(11, ser_record("ok", duration_s=1.0))]


def test_style_callback_false_still_suppresses_when_env_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROMPT_NOTES_SWITCH, "1")
    stored, sink = _store_sink()
    rec = _recording("turn-style", "b")
    readings = EmotionReadings(FakeAnalyser(["ok"]), sink)
    try:
        readings.start(rec, ONE_SECOND)
        assert readings.wait_idle(5)
        messages, _ = _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=12,
            client_turn_id="turn-style",
            words="Short and clear check.",
            recording=rec,
            emotion_notes=lambda: False,
        )
        assert readings.wait_idle(5)
    finally:
        readings.close()

    assert [m["role"] for m in messages] == ["system", "user"]
    assert stored == [(12, ser_record("ok", duration_s=1.0))]


def test_late_carryover_suppressed_while_late_reading_still_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROMPT_NOTES_SWITCH, "0")
    stored, sink = _store_sink()
    started = threading.Event()
    release = threading.Event()

    class _SlowFirst(FakeAnalyser):
        def __init__(self) -> None:
            super().__init__(["ok", "ok"])
            self._calls = 0

        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
        ) -> dict[str, object]:
            self._calls += 1
            if self._calls == 1:
                started.set()
                assert release.wait(5)
            return super().analyze(pcm16, sample_rate_hz, language=language)

    rec1 = _recording("turn-1", "a")
    rec2 = _recording("turn-2", "b")
    readings = EmotionReadings(_SlowFirst(), sink)
    try:
        readings.start(rec1, ONE_SECOND)
        assert started.wait(5)
        # Turn 1 hits reply boundary while SER is still running -> binds anchor.
        msg1, _ = _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=20,
            client_turn_id="turn-1",
            words="First long message.",
            recording=rec1,
        )
        assert [m["role"] for m in msg1] == ["system", "user"]

        # Turn 1 SER finishes late: must persist to SQLite, must NOT store/emit carryover.
        release.set()
        assert readings.wait_idle(5)
        assert stored == [(20, ser_record("ok", duration_s=1.0))]
        assert readings.counts().get("carryover.stored", 0) == 0

        # Turn 2 runs: neither carryover nor same-turn voice-tone note may reach the prompt.
        readings.start(rec2, ONE_SECOND)
        assert readings.wait_idle(5)
        msg2, _ = _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=21,
            client_turn_id="turn-2",
            words="Second message.",
            recording=rec2,
        )
        assert readings.wait_idle(5)
    finally:
        readings.close()

    assert [m["role"] for m in msg2] == ["system", "user"]
    assert all("voice-tone estimate" not in str(m["content"]).lower() for m in msg2)
    assert [tid for tid, _ in stored] == [20, 21]


def test_late_carryover_still_delivered_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROMPT_NOTES_SWITCH, raising=False)
    stored, sink = _store_sink()
    started = threading.Event()
    release = threading.Event()

    class _SlowFirst(FakeAnalyser):
        def __init__(self) -> None:
            super().__init__(["ok"])
            self._calls = 0

        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
        ) -> dict[str, object]:
            self._calls += 1
            if self._calls == 1:
                started.set()
                assert release.wait(5)
            return super().analyze(pcm16, sample_rate_hz, language=language)

    rec1 = _recording("turn-1", "a")
    rec2 = _recording("turn-2", "b")
    readings = EmotionReadings(_SlowFirst(), sink)
    try:
        readings.start(rec1, ONE_SECOND)
        assert started.wait(5)
        _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=25,
            client_turn_id="turn-1",
            words="First message.",
            recording=rec1,
        )
        release.set()
        assert readings.wait_idle(5)
        assert readings.counts().get("carryover.stored") == 1
        msg2, _ = _run_assembler_turn(
            monkeypatch,
            readings,
            turn_id=26,
            client_turn_id="turn-2",
            words="Second message.",
            recording=rec2,
        )
    finally:
        readings.close()

    assert any("Late voice-tone estimate" in str(m["content"]) for m in msg2)
    assert stored == [(25, ser_record("ok", duration_s=1.0))]


def test_consume_late_carryover_drops_prequeued_reading_when_switch_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROMPT_NOTES_SWITCH, raising=False)
    _, sink = _store_sink()
    readings = EmotionReadings(FakeAnalyser(["ok"]), sink)
    try:
        rec = _recording("turn-1", "c")
        anchor = EmotionAnchor(30, "sess-ser", "ts", "turn-1", "original", "hello", rec)
        with readings._lock:  # pyright: ignore[reportPrivateUsage]
            readings._record_late_carryover(  # pyright: ignore[reportPrivateUsage]
                anchor, Reading("ok", ser_record("ok", duration_s=1.0))
            )
        monkeypatch.setenv(PROMPT_NOTES_SWITCH, "off")
        assert readings.consume_late_carryover("sess-ser", before_turn_id=31) is None
        # Even if re-enabled later, the dropped stale reading must not resurface.
        monkeypatch.setenv(PROMPT_NOTES_SWITCH, "1")
        assert readings.consume_late_carryover("sess-ser", before_turn_id=32) is None
    finally:
        readings.close()
