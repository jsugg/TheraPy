"""Realtime capture regression tests.

Prove: the exact transcript reaches restricted capture exactly once, the
broad plane carries no content, and interruption yields an explicit
`incomplete` terminal with the partial stream preserved.
"""

import asyncio
import io
import json
import logging
from collections.abc import Coroutine, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.observers.base_observer import FrameProcessed, FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)

from tests.utils.broad_log import capture_broad_log
from therapy.integrations.pipecat.observability import (
    InteractionCaptureObserver,
    build_task_telemetry,
)
from therapy.observability.capture import (
    set_capture_service,
    start_capture,
)
from therapy.observability.config import ObservabilityConfig
from therapy.observability.context import TraceContext, trace_scope
from therapy.observability.interactions import JsonValue, require_json_object
from therapy.observability.journal import (
    JournalStore,
    LoadedInteraction,
)

TRANSCRIPT_CANARY = "OBS-TEST-VOICE-TRANSCRIPT-9f2c"
SYSTEM_CANARY = "OBS-TEST-SYSTEM-PROMPT-7d1a"
COMPLETION_CANARY = "OBS-TEST-COMPLETION-3b8e"
CLIENT_TURN_ID = "37a669fe-75ef-4983-8f96-304a5163875b"
OTHER_TURN_ID = "75edcf17-43ae-46df-bc13-5f8a31490703"


class _FakeLLM(FrameProcessor):
    pass


def _pushed(
    frame: Frame,
    *,
    source: FrameProcessor | None = None,
    destination: FrameProcessor | None = None,
) -> FramePushed:
    fallback = _FakeLLM()
    return FramePushed(
        source=source or fallback,
        destination=destination or fallback,
        frame=frame,
        direction=FrameDirection.DOWNSTREAM,
        timestamp=0,
    )


def _processed(frame: Frame, processor: FrameProcessor) -> FrameProcessed:
    return FrameProcessed(
        processor=processor,
        frame=frame,
        direction=FrameDirection.DOWNSTREAM,
        timestamp=0,
    )


def _context_frame(turn_ids: tuple[str, ...] = ()) -> LLMContextFrame:
    context = LLMContext(
        messages=[
            {"role": "system", "content": SYSTEM_CANARY},
            {"role": "user", "content": TRANSCRIPT_CANARY},
        ]
    )
    frame = LLMContextFrame(context=context)
    frame.metadata["therapy.client_turn_ids"] = turn_ids
    return frame


@pytest.fixture
def broad_log() -> Iterator[io.StringIO]:
    """Shadows the conftest fixture only to widen it to DEBUG."""
    with capture_broad_log(logging.DEBUG) as stream:
        yield stream


def _drive(
    observer: InteractionCaptureObserver, llm: _FakeLLM, *, interrupt: bool
) -> Coroutine[object, object, None]:
    async def scenario() -> None:
        frame = _context_frame()
        await observer.on_push_frame(_pushed(frame, destination=llm))
        await observer.on_process_frame(_processed(frame, llm))
        await observer.on_push_frame(_pushed(LLMFullResponseStartFrame(), source=llm))
        await observer.on_push_frame(
            _pushed(LLMTextFrame(text=COMPLETION_CANARY[:12]), source=llm)
        )
        if interrupt:
            await observer.on_push_frame(_pushed(InterruptionFrame(), destination=llm))
        else:
            await observer.on_push_frame(
                _pushed(LLMTextFrame(text=COMPLETION_CANARY[12:]), source=llm)
            )
            await observer.on_push_frame(_pushed(LLMFullResponseEndFrame(), source=llm))

    return scenario()


def test_an_interruption_the_model_forwards_ends_its_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply deadline queues its interruption straight into the model; the
    observer only sees the model pass it on, and that is still the model being
    stopped."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        llm = _FakeLLM()
        downstream = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="ollama", requested_model="m"
        )
        try:
            frame = _context_frame()
            await observer.on_push_frame(_pushed(frame, destination=llm))
            await observer.on_process_frame(_processed(frame, llm))
            await observer.on_push_frame(
                _pushed(LLMFullResponseStartFrame(), source=llm)
            )
            await observer.on_push_frame(
                _pushed(InterruptionFrame(), source=llm, destination=downstream)
            )
            assert runtime.writer is not None
            await runtime.writer.flush()
            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1
            interaction = _loaded(store, ids[0])["interaction"]
            assert interaction["status"] == "incomplete", interaction
            terminal_json = interaction["terminal_json"]
            assert terminal_json is not None
            assert json.loads(terminal_json)["reason"] == "barge_in"
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_an_interruption_that_never_reaches_the_model_leaves_its_attempt_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interruption sent elsewhere (the user aggregator's upstream copy) does
    not stop the model, so it must not end the attempt the model is still in."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        llm = _FakeLLM()
        elsewhere = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="ollama", requested_model="m"
        )
        try:
            frame = _context_frame()
            await observer.on_push_frame(_pushed(frame, destination=llm))
            await observer.on_process_frame(_processed(frame, llm))
            await observer.on_push_frame(
                _pushed(LLMFullResponseStartFrame(), source=llm)
            )
            await observer.on_push_frame(
                _pushed(InterruptionFrame(), source=elsewhere, destination=elsewhere)
            )
            await observer.on_push_frame(
                _pushed(LLMTextFrame(text=COMPLETION_CANARY), source=llm)
            )
            await observer.on_push_frame(_pushed(LLMFullResponseEndFrame(), source=llm))
            assert runtime.writer is not None
            await runtime.writer.flush()
            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1
            loaded = _loaded(store, ids[0])
            assert loaded["interaction"]["status"] == "succeeded", loaded["interaction"]
        finally:
            await runtime.close()

    asyncio.run(scenario())


def _loaded(store: JournalStore, interaction_id: str) -> LoadedInteraction:
    loaded = store.load(interaction_id)
    assert loaded is not None
    return loaded


def _attempt_events(stream: io.StringIO) -> list[dict[str, JsonValue]]:
    events = [
        require_json_object(json.loads(line), "test.log.event")
        for line in stream.getvalue().splitlines()
    ]
    return [
        event
        for event in events
        if event.get("event.name") in {"llm.attempt_started", "llm.attempt"}
    ]


@pytest.mark.parametrize(
    ("turn_ids", "expected"),
    [
        ((CLIENT_TURN_ID,), CLIENT_TURN_ID),
        ((CLIENT_TURN_ID.replace("-", "").upper(),), CLIENT_TURN_ID),
        ((CLIENT_TURN_ID, OTHER_TURN_ID), None),
        ((), None),
        ((TRANSCRIPT_CANARY,), None),
        ((CLIENT_TURN_ID, TRANSCRIPT_CANARY), None),
        (CLIENT_TURN_ID, None),
        ((17,), None),
    ],
)
def test_attempt_events_attribute_only_a_valid_singleton_processed_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    turn_ids: object,
    expected: str | None,
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)

    async def scenario() -> None:
        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        llm = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="ollama", requested_model="m"
        )
        try:
            frame = _context_frame()
            frame.metadata["therapy.client_turn_ids"] = turn_ids
            await observer.on_process_frame(_processed(frame, llm))
            with trace_scope(TraceContext("a" * 32, "b" * 16)):
                await observer.on_push_frame(
                    _pushed(LLMFullResponseStartFrame(), source=llm)
                )
            frame.metadata["therapy.client_turn_ids"] = (OTHER_TURN_ID,)
            with trace_scope(TraceContext("c" * 32, "d" * 16)):
                await observer.on_push_frame(
                    _pushed(LLMFullResponseEndFrame(), source=llm)
                )
            assert runtime.store is not None
            assert runtime.writer is not None
            await runtime.writer.flush()
            (interaction_id,) = list(runtime.store.iter_interaction_ids())
            row = _loaded(runtime.store, interaction_id)["interaction"]
            assert TRANSCRIPT_CANARY in str(row["canonical_request_json"])
        finally:
            await runtime.close()

    asyncio.run(scenario())
    events = _attempt_events(broad_log)
    assert [event["event.name"] for event in events] == [
        "llm.attempt_started",
        "llm.attempt",
    ]
    for event in events:
        assert event["operation"] == "reply"
        if expected is None:
            assert "turn_id" not in event
        else:
            assert event["turn_id"] == expected
        assert event["trace_id"] == "a" * 32
        assert event["span_id"] == "b" * 16
    assert TRANSCRIPT_CANARY not in broad_log.getvalue()


def test_a_reply_attempt_names_the_connection_it_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """C2 S2: a handed-off turn is attributed by `pc_id` on `llm.attempt_started`.

    Direct, and through the telemetry the pipeline builds its worker with.
    """
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)

    async def scenario() -> None:
        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        llm = _FakeLLM()
        direct = InteractionCaptureObserver(
            llm,
            session_id=None,
            provider="ollama",
            requested_model="m",
            pc_id="peer-direct",
        )
        wired = build_task_telemetry(llm, session_id=None, pc_id="peer-wired")[
            "observers"
        ][0]
        assert isinstance(wired, InteractionCaptureObserver)
        try:
            for observer in (direct, wired):
                await _drive(observer, llm, interrupt=False)
        finally:
            await runtime.close()

    asyncio.run(scenario())

    started = [
        event
        for event in _attempt_events(broad_log)
        if event["event.name"] == "llm.attempt_started"
    ]
    print(f"[attempts] {started}")
    assert [(event["operation"], event.get("pc_id")) for event in started] == [
        ("reply", "peer-direct"),
        ("reply", "peer-wired"),
    ]


@pytest.mark.parametrize("processed_context", [False, True])
def test_synthetic_response_requires_a_fresh_processed_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    processed_context: bool,
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)

    async def response(observer: InteractionCaptureObserver, llm: _FakeLLM) -> None:
        for frame in (
            LLMFullResponseStartFrame(),
            LLMTextFrame(text=COMPLETION_CANARY),
            LLMFullResponseEndFrame(),
        ):
            await observer.on_push_frame(_pushed(frame, source=llm))

    async def scenario() -> None:
        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        llm = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="ollama", requested_model="m"
        )
        try:
            context = _context_frame((CLIENT_TURN_ID,))
            await observer.on_push_frame(_pushed(context, destination=llm))
            if processed_context:
                await observer.on_process_frame(_processed(context, llm))
                await response(observer, llm)
            else:
                await observer.on_process_frame(_processed(context, _FakeLLM()))
            await response(observer, llm)
            assert runtime.writer is not None
            await runtime.writer.flush()
            assert runtime.store is not None
            assert len(list(runtime.store.iter_interaction_ids())) == int(
                processed_context
            )
        finally:
            await runtime.close()

    asyncio.run(scenario())
    assert len(_attempt_events(broad_log)) == 2 * int(processed_context)


def test_queued_context_cannot_replace_the_processed_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)

    async def scenario() -> None:
        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        llm = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="ollama", requested_model="m"
        )
        try:
            current = _context_frame((CLIENT_TURN_ID,))
            queued = LLMContextFrame(
                context=LLMContext(messages=[{"role": "user", "content": "next turn"}])
            )
            queued.metadata["therapy.client_turn_ids"] = (OTHER_TURN_ID,)
            await observer.on_push_frame(_pushed(current, destination=llm))
            await observer.on_process_frame(_processed(current, llm))
            await observer.on_push_frame(_pushed(queued, destination=llm))
            await observer.on_push_frame(
                _pushed(LLMFullResponseStartFrame(), source=llm)
            )
            await observer.on_push_frame(_pushed(LLMFullResponseEndFrame(), source=llm))
            assert runtime.writer is not None
            await runtime.writer.flush()
            assert runtime.store is not None
            (interaction_id,) = list(runtime.store.iter_interaction_ids())
            request = _loaded(runtime.store, interaction_id)["interaction"][
                "canonical_request_json"
            ]
            assert TRANSCRIPT_CANARY in str(request)
            assert "next turn" not in str(request)
        finally:
            await runtime.close()

    asyncio.run(scenario())
    events = _attempt_events(broad_log)
    assert len(events) == 2
    assert all(event["turn_id"] == CLIENT_TURN_ID for event in events)


def test_transcript_reaches_restricted_capture_once_and_never_broad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        llm = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id="sess-rt-1", provider="ollama", requested_model="m"
        )
        try:
            await _drive(observer, llm, interrupt=False)
            assert runtime.writer is not None
            await runtime.writer.flush()
            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1  # exactly once
            loaded = _loaded(store, ids[0])
            row = loaded["interaction"]
            assert row["status"] == "succeeded"
            assert row["operation"] == "reply"
            canonical_request_json = row["canonical_request_json"]
            assert canonical_request_json is not None
            request = json.loads(canonical_request_json)
            assert request["system_instructions"] == SYSTEM_CANARY
            assert TRANSCRIPT_CANARY in json.dumps(request["messages"])
            terminal_json = row["terminal_json"]
            assert terminal_json is not None
            terminal = json.loads(terminal_json)
            assert terminal["response"]["completion"] == COMPLETION_CANARY
            deltas: list[str] = []
            for event in loaded["events"]:
                payload_json = event["payload_json"]
                assert payload_json is not None
                payload = json.loads(payload_json)
                delta = payload["delta"]
                assert isinstance(delta, str)
                deltas.append(delta)
            assert "".join(deltas) == COMPLETION_CANARY
        finally:
            await runtime.close()

    asyncio.run(scenario())

    broad = broad_log.getvalue()
    for canary in (TRANSCRIPT_CANARY, SYSTEM_CANARY, COMPLETION_CANARY):
        assert canary not in broad, "content leaked into broad output"


def test_interruption_yields_explicit_incomplete_with_partial_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        llm = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="anthropic", requested_model="m"
        )
        try:
            await _drive(observer, llm, interrupt=True)
            assert runtime.writer is not None
            await runtime.writer.flush()
            store = runtime.store
            assert store is not None
            ids = list(store.iter_interaction_ids())
            assert len(ids) == 1
            loaded = _loaded(store, ids[0])
            assert loaded["interaction"]["status"] == "incomplete"
            terminal_json = loaded["interaction"]["terminal_json"]
            assert terminal_json is not None
            terminal = json.loads(terminal_json)
            assert terminal["reason"] == "barge_in"
            assert len(loaded["events"]) == 1  # partial stream preserved
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_task_telemetry_kwargs_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """No product session ID as conversation ID; tracing off without the
    owned provider; observers wired."""
    set_capture_service(None)
    llm = _FakeLLM()
    kwargs = build_task_telemetry(
        llm, session_id="sess-product-42", pc_id="peer-telemetry"
    )
    assert kwargs["enable_tracing"] is False  # owned provider not installed
    assert kwargs["enable_turn_tracking"] is False
    conversation_id = kwargs["conversation_id"]
    observers = kwargs["observers"]
    assert isinstance(conversation_id, str)
    assert isinstance(observers, list)
    assert conversation_id.startswith("tele-")
    assert "sess-product-42" not in conversation_id
    assert len(observers) == 2  # capture + MetricsFrame adapter
    assert isinstance(observers[0], InteractionCaptureObserver)


def test_sdp_never_appears_in_capture_or_broad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """The adapter has no SDP path at all; prove a journaled attempt and the
    broad stream contain no SDP markers even when the context is polluted."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    config = ObservabilityConfig.from_env()

    async def scenario() -> None:
        runtime = await start_capture(config, build_version="test")
        llm = _FakeLLM()
        observer = InteractionCaptureObserver(
            llm, session_id=None, provider="ollama", requested_model="m"
        )
        try:
            await _drive(observer, llm, interrupt=False)
            assert runtime.writer is not None
            await runtime.writer.flush()
        finally:
            await runtime.close()

    asyncio.run(scenario())
    combined = broad_log.getvalue()
    for marker in ("v=0", "a=candidate", "ice-ufrag"):
        assert marker not in combined

    journal_bytes = (tmp_path / "interaction-journal.sqlite3").read_bytes()
    assert b"a=candidate" not in journal_bytes
    assert b"ice-ufrag" not in journal_bytes


@pytest.mark.parametrize("failure", ["BadRequestError", "KeyError"])
def test_a_reply_the_model_failed_is_an_error_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    failure: str,
) -> None:
    """Pipecat's Anthropic service turns a rejected request (HTTP 400) or a local
    adapter crash into an ErrorFrame followed by an empty end of response; that
    attempt is an error, never a success."""
    import httpx
    from anthropic import AsyncAnthropic
    from pipecat.frames.frames import ErrorFrame
    from pipecat.processors.aggregators.llm_context import LLMSpecificMessage
    from pipecat.services.anthropic.llm import AnthropicLLMService

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    requests: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": f"rejected {COMPLETION_CANARY}",
                },
            },
        )

    async def scenario() -> None:
        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(respond), trust_env=False
        )
        try:
            async with AsyncAnthropic(
                api_key="synthetic", max_retries=0, http_client=http
            ) as client:
                service = AnthropicLLMService(
                    api_key="synthetic",
                    client=client,
                    settings=AnthropicLLMService.Settings(model="synthetic-model"),
                )
                observers = build_task_telemetry(
                    service, session_id=None, pc_id="synthetic"
                )["observers"]
                observer = observers[0]
                assert isinstance(observer, InteractionCaptureObserver)
                pushed: list[Frame] = []

                async def push(
                    frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
                ) -> None:
                    pushed.append(frame)
                    await observer.on_push_frame(
                        FramePushed(
                            source=service,
                            destination=service,
                            frame=frame,
                            direction=direction,
                            timestamp=0,
                        )
                    )

                monkeypatch.setattr(service, "push_frame", push)
                frame = _context_frame((CLIENT_TURN_ID,))
                if failure == "KeyError":
                    frame.context.add_message(
                        LLMSpecificMessage(
                            llm="anthropic",
                            message={"type": "thought", "text": "", "signature": "sig"},
                        )
                    )
                await observer.on_process_frame(_processed(frame, service))
                await service.process_frame(frame, FrameDirection.DOWNSTREAM)
                assert [type(f) for f in pushed if isinstance(f, ErrorFrame)] == [
                    ErrorFrame
                ]
                assert isinstance(pushed[-1], LLMFullResponseEndFrame)
            assert requests == ([] if failure == "KeyError" else ["/v1/messages"])
            assert runtime.writer is not None
            await runtime.writer.flush()
            assert runtime.store is not None
            (interaction_id,) = list(runtime.store.iter_interaction_ids())
            assert (
                _loaded(runtime.store, interaction_id)["interaction"]["status"]
                == "failed"
            )
        finally:
            await runtime.close()

    asyncio.run(scenario())
    finished = [
        event
        for event in _attempt_events(broad_log)
        if event["event.name"] == "llm.attempt"
    ]
    assert [(event["outcome"], event.get("error.type")) for event in finished] == [
        ("error", failure)
    ]
    assert finished[0]["turn_id"] == CLIENT_TURN_ID
    broad = broad_log.getvalue()
    for canary in (TRANSCRIPT_CANARY, SYSTEM_CANARY, COMPLETION_CANARY):
        assert canary not in broad, "content leaked into broad output"


@pytest.mark.parametrize("status", [401, 402, 403, 429])
def test_provider_denial_with_spoken_fallback_is_recorded_as_error_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    status: int,
) -> None:
    """In production, on_provider_denied replaces 401/402/403/429 ErrorFrames
    with a spoken fallback line. The attempt must STILL be journaled as failed
    and increment outcome='error' (never 'success'), while speaking the fallback."""
    import httpx
    from anthropic import AsyncAnthropic
    from pipecat.services.anthropic.llm import AnthropicLLMService

    from therapy.observability import telemetry

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    metric_calls: list[tuple[str, float | int, dict[str, str] | None]] = []

    def _record_metric(
        name: str, value: float | int, attributes: dict[str, str] | None = None
    ) -> None:
        metric_calls.append(
            (name, value, dict(attributes) if attributes is not None else None)
        )

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)

    async def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "type": "error",
                "error": {
                    "type": "rate_limit_error" if status == 429 else "authentication_error",
                    "message": f"denied {COMPLETION_CANARY}",
                },
            },
        )

    fallback_line = "Precisei pausar um instante."

    async def on_denied(_denial: object) -> str:
        return fallback_line

    spoken: list[str] = []

    async def scenario() -> None:
        from pipecat.clocks.system_clock import SystemClock
        from pipecat.frames.frames import StartFrame
        from pipecat.pipeline.worker_observer import WorkerObserver
        from pipecat.processors.frame_processor import FrameProcessorSetup
        from pipecat.utils.asyncio.task_manager import TaskManager

        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        # Delay journal open so WorkerObserver is still awaiting start_attempt()
        # when the provider denial fires (reproduces the real queued-observer race).
        base_start_attempt = runtime.service.start_attempt

        async def delayed_start_attempt(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.05)
            return await base_start_attempt(*args, **kwargs)

        monkeypatch.setattr(runtime.service, "start_attempt", delayed_start_attempt)
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(respond), trust_env=False
        )
        worker_observer: WorkerObserver | None = None
        try:
            async with AsyncAnthropic(
                api_key="synthetic", max_retries=0, http_client=http
            ) as client:
                service = AnthropicLLMService(
                    api_key="synthetic",
                    client=client,
                    settings=AnthropicLLMService.Settings(model="synthetic-model"),
                )
                observers = build_task_telemetry(
                    service,
                    session_id=None,
                    pc_id="synthetic",
                    provider="anthropic",
                    on_provider_denied=on_denied,
                )["observers"]
                task_manager = TaskManager()
                worker_observer = WorkerObserver(observers=observers)
                await worker_observer.setup(task_manager)
                await worker_observer.start()

                class _Sink(FrameProcessor):
                    async def process_frame(
                        self, frame: Frame, direction: FrameDirection
                    ) -> None:
                        await super().process_frame(frame, direction)
                        if isinstance(frame, LLMTextFrame):
                            spoken.append(frame.text)

                sink = _Sink()
                setup = FrameProcessorSetup(
                    clock=SystemClock(),
                    task_manager=task_manager,
                    observer=worker_observer,
                    pipeline_worker=cast(Any, None),
                )
                await service.setup(setup)
                await sink.setup(setup)
                service.link(sink)
                await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
                frame = _context_frame((CLIENT_TURN_ID,))
                await service.process_frame(frame, FrameDirection.DOWNSTREAM)
                # Wait for WorkerObserver's queued proxy to drain the attempt end.
                for proxy in (worker_observer._proxies or {}).values():  # pyright: ignore[reportPrivateUsage]
                    await cast(asyncio.Queue[object], proxy.queue).join()  # pyright: ignore[reportUnknownMemberType]
            assert runtime.writer is not None
            await runtime.writer.flush()
            assert runtime.store is not None
            (interaction_id,) = list(runtime.store.iter_interaction_ids())
            loaded = _loaded(runtime.store, interaction_id)
            assert loaded["interaction"]["status"] == "failed"
            terminal = json.loads(loaded["interaction"]["terminal_json"] or "{}")
            assert terminal["error"]["http_status"] == status
        finally:
            if worker_observer is not None:
                await worker_observer.stop()
            await runtime.close()

    asyncio.run(scenario())
    assert spoken == [fallback_line]
    finished = [
        event
        for event in _attempt_events(broad_log)
        if event["event.name"] == "llm.attempt"
    ]
    assert len(finished) == 1
    assert finished[0]["outcome"] == "error"
    assert (
        "therapy_llm_requests_total",
        1,
        {"provider": "anthropic", "operation": "reply", "outcome": "error"},
    ) in metric_calls
    assert (
        "therapy_llm_requests_total",
        1,
        {"provider": "anthropic", "operation": "reply", "outcome": "success"},
    ) not in metric_calls
    if status == 429:
        assert (
            "therapy_llm_rate_limits_total",
            1,
            {"provider": "anthropic", "operation": "reply"},
        ) in metric_calls
    broad = broad_log.getvalue()
    for canary in (TRANSCRIPT_CANARY, SYSTEM_CANARY, COMPLETION_CANARY):
        assert canary not in broad, "content leaked into broad output"


def test_raw_stream_timeout_after_headers_is_recorded_as_error_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
) -> None:
    """Pipecat catches httpx.TimeoutException during SSE reading and fires
    on_completion_timeout without pushing an ErrorFrame; the attempt must still
    fail and increment outcome='error'."""
    import httpx
    from anthropic import AsyncAnthropic
    from pipecat.services.anthropic.llm import AnthropicLLMService

    from therapy.observability import telemetry

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    metric_calls: list[tuple[str, float | int, dict[str, str] | None]] = []

    def _record_metric(
        name: str, value: float | int, attributes: dict[str, str] | None = None
    ) -> None:
        metric_calls.append(
            (name, value, dict(attributes) if attributes is not None else None)
        )

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)

    class _TimingOutStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield (
                b'event: message_start\ndata: {"type":"message_start","message":'
                b'{"id":"msg_1","type":"message","role":"assistant","model":"synthetic-model",'
                b'"content":[],"stop_reason":null,"stop_sequence":null,'
                b'"usage":{"input_tokens":5,"output_tokens":0}}}\n\n'
            )
            raise httpx.ReadTimeout("stream timed out")

    async def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_TimingOutStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def scenario() -> None:
        from pipecat.clocks.system_clock import SystemClock
        from pipecat.frames.frames import StartFrame
        from pipecat.pipeline.worker_observer import WorkerObserver
        from pipecat.processors.frame_processor import FrameProcessorSetup
        from pipecat.utils.asyncio.task_manager import TaskManager

        runtime = await start_capture(
            ObservabilityConfig.from_env(), build_version="test"
        )
        base_start_attempt = runtime.service.start_attempt

        async def delayed_start_attempt(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.05)
            return await base_start_attempt(*args, **kwargs)

        monkeypatch.setattr(runtime.service, "start_attempt", delayed_start_attempt)
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(respond), trust_env=False
        )
        worker_observer: WorkerObserver | None = None
        try:
            async with AsyncAnthropic(
                api_key="synthetic", max_retries=0, http_client=http
            ) as client:
                service = AnthropicLLMService(
                    api_key="synthetic",
                    client=client,
                    settings=AnthropicLLMService.Settings(model="synthetic-model"),
                )
                observers = build_task_telemetry(
                    service,
                    session_id=None,
                    pc_id="synthetic",
                    provider="anthropic",
                )["observers"]
                task_manager = TaskManager()
                worker_observer = WorkerObserver(observers=observers)
                await worker_observer.setup(task_manager)
                await worker_observer.start()

                class _Sink(FrameProcessor):
                    async def process_frame(
                        self, frame: Frame, direction: FrameDirection
                    ) -> None:
                        await super().process_frame(frame, direction)

                sink = _Sink()
                setup = FrameProcessorSetup(
                    clock=SystemClock(),
                    task_manager=task_manager,
                    observer=worker_observer,
                    pipeline_worker=cast(Any, None),
                )
                await service.setup(setup)
                await sink.setup(setup)
                service.link(sink)
                await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
                frame = _context_frame((CLIENT_TURN_ID,))
                await service.process_frame(frame, FrameDirection.DOWNSTREAM)
                for proxy in (worker_observer._proxies or {}).values():  # pyright: ignore[reportPrivateUsage]
                    await cast(asyncio.Queue[object], proxy.queue).join()  # pyright: ignore[reportUnknownMemberType]
            assert runtime.writer is not None
            await runtime.writer.flush()
            assert runtime.store is not None
            (interaction_id,) = list(runtime.store.iter_interaction_ids())
            assert (
                _loaded(runtime.store, interaction_id)["interaction"]["status"]
                == "failed"
            )
        finally:
            if worker_observer is not None:
                await worker_observer.stop()
            await runtime.close()

    asyncio.run(scenario())
    finished = [
        event
        for event in _attempt_events(broad_log)
        if event["event.name"] == "llm.attempt"
    ]
    assert len(finished) == 1
    assert finished[0]["outcome"] == "error"
    assert (
        "therapy_llm_requests_total",
        1,
        {"provider": "anthropic", "operation": "reply", "outcome": "error"},
    ) in metric_calls
    assert (
        "therapy_llm_requests_total",
        1,
        {"provider": "anthropic", "operation": "reply", "outcome": "success"},
    ) not in metric_calls
