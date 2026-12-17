"""The emotion reading of a voice message as context in the request that answers it."""

import asyncio
import copy
import json
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.unit.test_reply_context_tools import (
    _requests as _provider_requests,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.fake_ser import FakeAnalyser, ser_record
from therapy.integrations.pipecat import pipeline as pipeline_module
from therapy.integrations.pipecat.pipeline import (
    PersistedVoiceTurn,
    UserTurnAssembler,
    UserTurnBuffer,
)
from therapy.memory.store import EmotionAnchor, EmotionRecording
from therapy.perception.ser_adapter import (
    SWITCH,
    AnalyserStarting,
    EmotionReadings,
    Reading,
    analyser_from_environment,
    context_line,
    late_carryover_line,
)

CLIENT_TURN = "37a669fe-75ef-4983-8f96-304a5163875b"
WORDS = "I had a long day."
RECORDING = EmotionRecording("test-session", CLIENT_TURN, "original", "claim", 16_000, 16_000, "a" * 64)
ONE_SECOND = b"\x10\x00" * 16_000
HISTORY: list[dict[str, str]] = [
    {"role": "system", "content": "You are a supportive companion."},
    {"role": "user", "content": "Hello."},
    {"role": "assistant", "content": "Hi, how are you?"},
]


def _request(
    monkeypatch: pytest.MonkeyPatch,
    emotion: EmotionReadings | None,
    *,
    before_boundary: Callable[[], None] | None = None,
    turn_id: int = 17,
) -> LLMContextFrame:
    buffer = UserTurnBuffer()
    buffer.add_text(WORDS, "en", CLIENT_TURN)

    def persist(
        audio: bytes,
        text: str,
        language: str,
        client_turn_id: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn:
        return PersistedVoiceTurn(
            id=turn_id, session_id="test-session", emotion_recording=RECORDING,
            emotion_anchor=EmotionAnchor(
                turn_id, "test-session", "timestamp", CLIENT_TURN, "original", text, RECORDING,
            ),
        )

    if emotion is None:
        assembler = UserTurnAssembler(buffer, persist_client_turn=persist)
    else:
        assembler = UserTurnAssembler(
            buffer, persist_client_turn=persist, emotion=emotion
        )
    forwarded: list[LLMContextFrame] = []

    async def collect(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if isinstance(frame, LLMContextFrame):
            forwarded.append(frame)

    monkeypatch.setattr(assembler, "push_frame", collect)

    async def scenario() -> None:
        if before_boundary is not None:
            before_boundary()
        await assembler.process_frame(
            LLMContextFrame(context=LLMContext(messages=copy.deepcopy(HISTORY))),  # type: ignore[arg-type]
            FrameDirection.DOWNSTREAM,
        )

    asyncio.run(scenario())
    assert len(forwarded) == 1
    return forwarded[0]


def _messages(frame: LLMContextFrame) -> list[dict[str, object]]:
    return [dict(message) for message in frame.context.get_messages()]  # type: ignore[arg-type]


class _Stored:
    def __init__(self) -> None:
        self.rows: list[tuple[int, dict[str, object]]] = []

    def __call__(self, turn_id: int | EmotionAnchor, record: dict[str, object]) -> None:
        self.rows.append((turn_id.turn_id if isinstance(turn_id, EmotionAnchor) else turn_id, record))


def _base(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    return _messages(_request(monkeypatch, None))


def test_without_readings_the_request_is_the_base_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _base(monkeypatch)
    assert base == [*HISTORY, {"role": "user", "content": WORDS}]


def test_an_ok_reading_is_one_removable_line_just_before_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _Stored()
    readings = EmotionReadings(FakeAnalyser(["ok"]), stored)
    readings.start(RECORDING, ONE_SECOND)
    assert readings.wait_idle(5)

    messages = _messages(_request(monkeypatch, readings))

    line = {
        "role": "system",
        "content": context_line(Reading("ok", ser_record("ok", duration_s=1.0))),
    }
    assert messages[-2:] == [line, {"role": "user", "content": WORDS}]
    assert [m for m in messages if m != line] == _base(monkeypatch)
    assert readings.wait_idle(5)
    assert stored.rows == [(17, ser_record("ok", duration_s=1.0))]
    readings.close()


@pytest.mark.parametrize(
    "status",
    ["silent", "too_short", "too_long", "unreadable", "timeout", "model_error", "low_confidence", "language_unproven"],
)
def test_a_reading_without_a_verdict_leaves_the_request_unchanged(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    stored = _Stored()
    readings = EmotionReadings(FakeAnalyser([status]), stored)
    readings.start(RECORDING, ONE_SECOND)
    assert readings.wait_idle(5)

    messages = _messages(_request(monkeypatch, readings))

    assert messages == _base(monkeypatch)
    assert readings.wait_idle(5)
    if status == "model_error":
        assert stored.rows == []
    else:
        assert [record["status"] for _, record in stored.rows] == [status]
    readings.close()


def test_a_slow_reading_never_holds_the_reply_and_is_stored_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _Stored()
    analyser = FakeAnalyser(["slow:ok"])
    readings = EmotionReadings(analyser, stored)
    readings.start(RECORDING, ONE_SECOND)
    assert analyser.entered.wait(5)

    started = time.monotonic()
    request = _request(monkeypatch, readings)
    elapsed = time.monotonic() - started
    sent = copy.deepcopy(_messages(request))

    assert elapsed < 1.0
    assert sent == _base(monkeypatch)
    assert stored.rows == []

    analyser.release()
    assert readings.wait_idle(5)
    assert stored.rows == [(17, ser_record("ok", duration_s=1.0))]
    assert _messages(request) == sent
    readings.close()


def test_a_dead_analyser_leaves_the_request_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _Stored()
    readings = EmotionReadings(FakeAnalyser(["die"]), stored)
    readings.start(RECORDING, ONE_SECOND)
    assert readings.wait_idle(5)

    messages = _messages(_request(monkeypatch, readings))

    assert messages == _base(monkeypatch)
    assert messages[-1] == {"role": "user", "content": WORDS}
    assert stored.rows == []
    readings.close()


@pytest.mark.parametrize(("confidence", "reaches_reply"), [(0.351, True), (0.2, False)])
def test_a_medium_model_reading_reaches_the_reply_from_its_calibrated_floor(
    monkeypatch: pytest.MonkeyPatch, confidence: float, reaches_reply: bool,
) -> None:
    stored = _Stored()
    record = ser_record(
        confidence=confidence,
        model_sha256="f0a01d2dcfbc297a3360f75e3a2290a8cde269c525e940160260f910d2b46b5f",
    )

    class Returns(FakeAnalyser):
        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None,
        ) -> dict[str, object]:
            return record

    readings = EmotionReadings(Returns(), stored)
    try:
        readings.start(RECORDING, ONE_SECOND)
        assert readings.wait_idle(5)
        messages = _messages(_request(monkeypatch, readings))
        line = {"role": "system", "content": context_line(Reading("ok", record))}
        if reaches_reply:
            assert messages[-2:] == [line, {"role": "user", "content": WORDS}]
            assert [m for m in messages if m != line] == _base(monkeypatch)
        else:
            assert messages == _base(monkeypatch)
        assert readings.wait_idle(5)
        assert stored.rows == [(17, record)]
    finally:
        readings.close()


def test_the_probability_line_reaches_the_anthropic_and_ollama_requests_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = ser_record(
        top_label="sad", confidence=0.44,
        model_sha256="f0a01d2dcfbc297a3360f75e3a2290a8cde269c525e940160260f910d2b46b5f",
    )
    labels = {label: 0.03 for label in cast(dict[str, float], record["labels"])}
    labels.update(sad=0.44, neutral=0.29, calm=0.12)
    record["labels"] = labels
    record["frames"] = [{"start_s": 0.0, "end_s": 1.0, "labels": labels}]
    line = context_line(Reading("ok", record))
    assert "sad (about 45%), neutral (30%) or calm (10%)" in line
    assert "ambiguous" in line

    class Returns(FakeAnalyser):
        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None,
        ) -> dict[str, object]:
            return record

    readings = EmotionReadings(Returns(), _Stored())
    try:
        readings.start(RECORDING, ONE_SECOND)
        assert readings.wait_idle(5)
        messages = _messages(_request(monkeypatch, readings))
    finally:
        readings.close()
    assert {"role": "system", "content": line} in messages
    ollama, anthropic = _provider_requests(monkeypatch)(LLMContext(messages=messages))  # type: ignore[arg-type]
    for request in (ollama, anthropic):
        assert json.dumps(line)[1:-1] in json.dumps(request, default=str)


@pytest.mark.parametrize("reason", ["floor", "malformed", "unconfigured"])
def test_an_unusable_estimate_leaves_the_serialized_request_unchanged(
    monkeypatch: pytest.MonkeyPatch, reason: str,
) -> None:
    stored = _Stored()
    record = ser_record(confidence=0.89 if reason == "floor" else 0.95)
    if reason == "malformed":
        del record["model_id"]

    class Returns(FakeAnalyser):
        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None,
        ) -> dict[str, object]:
            return record

    analyser = analyser_from_environment({}) if reason == "unconfigured" else Returns()
    readings = EmotionReadings(analyser, stored)
    try:
        readings.start(RECORDING, ONE_SECOND)
        assert readings.wait_idle(5)
        assert _messages(_request(monkeypatch, readings)) == _base(monkeypatch)
        assert readings.wait_idle(5)
        assert stored.rows == ([(17, record)] if reason == "floor" else [])
    finally:
        readings.close()


def test_dimensions_of_a_low_confidence_reading_never_reach_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.perception.emotion_adapter import from_record
    from therapy.perception.emotion_mapping import EmotionMapping

    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "ser_v3" / "low_confidence.json"
    record = json.loads(fixture.read_text(encoding="utf-8"))
    values = [json.dumps(v) for v in record["dimensions"].values()]
    stored = _Stored()

    class Returns(FakeAnalyser):
        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None,
        ) -> dict[str, object]:
            return copy.deepcopy(record)

    readings = EmotionReadings(Returns(), stored)
    try:
        readings.start(RECORDING, ONE_SECOND)
        assert readings.wait_idle(5)
        messages = _messages(_request(monkeypatch, readings))
        assert readings.wait_idle(5)
    finally:
        readings.close()
    assert stored.rows == [(17, record)]
    assert messages == _base(monkeypatch)
    for request in _provider_requests(monkeypatch)(LLMContext(messages=messages)):  # type: ignore[arg-type]
        sent = json.dumps(request, default=str)
        assert "valence" not in sent
        assert not any(v in sent for v in values)

    reading = Reading("low_confidence", record)
    assert context_line(reading) == (
        "No voice-tone estimate for the user's next message: the reading was too uncertain to use."
    )
    assert late_carryover_line(reading) is None
    projected = from_record("turn", 0.0, 1.4, record)
    assert projected.status == "low_confidence"
    assert projected.frame is None
    assert EmotionMapping.load().project(projected) is None


def test_a_message_that_was_never_analysed_leaves_the_request_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = EmotionReadings(FakeAnalyser([]), _Stored())

    messages = _messages(_request(monkeypatch, readings))

    assert messages == _base(monkeypatch)
    readings.close()


def test_the_switch_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SWITCH, raising=False)
    assert pipeline_module._emotion_readings_for(None) is None  # pyright: ignore[reportPrivateUsage]


def test_switched_on_the_process_shares_one_coordinator_per_data_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.delenv("THERAPY_SER_PYTHON", raising=False)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    first = pipeline_module._emotion_readings_for(None)  # pyright: ignore[reportPrivateUsage]
    assert first is not None
    assert pipeline_module._emotion_readings_for(None) is first  # pyright: ignore[reportPrivateUsage]
    pipeline_module._emotion_readings.pop(str(tmp_path)).close()  # pyright: ignore[reportPrivateUsage]


def test_switched_on_a_reading_is_stored_with_the_configured_thread_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    analyser = FakeAnalyser(["ok"])
    analyser.max_threads = 3

    def configured(env: object) -> FakeAnalyser:
        return analyser

    monkeypatch.setattr(pipeline_module, "analyser_from_environment", configured)
    store = pipeline_module._memory_store_for(tmp_path)  # pyright: ignore[reportPrivateUsage]
    turn = store.add_turn(
        store.create_session(), "user", "voice", "en", WORDS, client_turn_id="turn-a"
    )
    readings = pipeline_module._emotion_readings_for(None)  # pyright: ignore[reportPrivateUsage]
    assert readings is not None
    try:
        readings.start("turn-a", ONE_SECOND)
        assert readings.wait_idle(5)
        readings.at_boundary("turn-a", store.emotion_anchor(turn, "turn-a"))
        assert readings.wait_idle(5)
        (stored,) = store.emotion_readings(turn)
        assert stored["max_threads"] == 3
    finally:
        pipeline_module._emotion_readings.pop(str(tmp_path)).close()  # pyright: ignore[reportPrivateUsage]


def test_a_note_leaves_the_request_with_the_row_it_belongs_to() -> None:
    from therapy.integrations.pipecat.dialogue_context import DialogueContext

    context = DialogueContext(LLMContext(messages=[]))
    context.install_words(1, "user", "withdrawn voice")
    context.install_words(2, "user", "remaining voice")
    note = {"role": "system", "content": context_line(Reading("not_ready"))}
    assert context.note_before(1, note)  # type: ignore[arg-type]
    frame = pipeline_module._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=context, history_excluding_rows=frozenset({1})
    )
    sent = pipeline_module._provider_request(frame).context.get_messages()  # pyright: ignore[reportPrivateUsage]
    assert sent == [{"role": "user", "content": "remaining voice"}]


class _SlowToLoad(FakeAnalyser):
    def __init__(self) -> None:
        super().__init__()
        self.loading = threading.Event()
        self.loaded = threading.Event()
        self.ready = False

    def warm_up(self) -> None:
        self.loading.set()
        self.loaded.wait(10)
        self.ready = True

    def analyze(self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None) -> dict[str, object]:
        if not self.ready:
            raise AnalyserStarting("loading")
        return super().analyze(pcm16, sample_rate_hz)


def _emotion_warm_step() -> Callable[[], None]:
    from therapy.voice.workers import service

    (step,) = [action for name, action in service._warmup_steps() if name == "emotion"]  # pyright: ignore[reportPrivateUsage]
    return step


def test_switched_on_ser_starts_with_the_worker_in_the_background(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    analyser = _SlowToLoad()

    def built(env: Mapping[str, str]) -> _SlowToLoad:
        return analyser

    monkeypatch.setattr(pipeline_module, "analyser_from_environment", built)
    step = _emotion_warm_step()
    began = time.monotonic()
    step()
    try:
        assert time.monotonic() - began < 0.5
        assert analyser.loading.wait(5)
        readings = pipeline_module._emotion_readings[str(tmp_path)]  # pyright: ignore[reportPrivateUsage]
        readings.start("turn-a", ONE_SECOND)
        assert readings.at_boundary("turn-a", 1).status == "starting"
    finally:
        analyser.loaded.set()
        pipeline_module._emotion_readings.pop(str(tmp_path)).close()  # pyright: ignore[reportPrivateUsage]


def test_switched_off_the_worker_starts_no_ser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    from therapy.voice.workers import service

    assert "emotion" not in dict(service._warmup_steps())  # pyright: ignore[reportPrivateUsage]
    assert str(tmp_path) not in pipeline_module._emotion_readings  # pyright: ignore[reportPrivateUsage]


def test_a_bad_setting_never_breaks_bot_or_worker_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_SER_PYTHON", "/nonexistent/python")
    monkeypatch.setenv("THERAPY_SER_MAX_THREADS", "lots")
    try:
        _emotion_warm_step()()
        readings = pipeline_module._emotion_readings_for(None)  # pyright: ignore[reportPrivateUsage]
        assert readings is not None
        readings.start("turn-a", ONE_SECOND)
        assert readings.wait_idle(5)
        assert readings.at_boundary("turn-a", 1).status == "unavailable"
    finally:
        held = pipeline_module._emotion_readings.pop(str(tmp_path), None)  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            held.close()
