"""Pipecat-only telemetry adapter, and the only module allowed to be one.

The ONLY module that converts Pipecat types into owned capture records.
Pipecat 1.5.0 exposes no documented hook for raw provider wire events
(SSE/NDJSON) from its LLM services, so the realtime attempt is captured at
the frame boundary — exact context/messages in, ordered text deltas, and
the aggregated completion — which O0's ADR records as the supported seam;
no undocumented internals are patched. Wire-level
`provider_native.ordered_events` for the realtime path therefore contains
frame-level evidence; the non-realtime path captures true native bodies.

`build_task_telemetry()` wires `PipelineWorker` per the pinned 1.5.0 snapshot:
`enable_tracing`/`enable_turn_tracking` only when the owned global provider
is installed (Pipecat then obtains tracers from it; its `pipecat`/
`pipecat.turn` scopes route restricted by default-deny), plus a telemetry
conversation ID that is never the product session ID.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Sequence
from contextvars import ContextVar
from typing import Any, Protocol, TypedDict, cast

import httpx
from openai import AsyncStream
from openai.types.chat import ChatCompletionChunk
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    ProcessingMetricsData,
    TTFAMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FrameProcessed, FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.frame_processor import FrameDirection

from therapy import llm_defaults
from therapy.dialogue.llm_transport import denial_from_exception, denial_from_response
from therapy.extensions import (
    InferenceRouteUnavailable,
    LLMUsageReport,
    ProviderQuotaOrAuthError,
)
from therapy.inference_routing import report_llm_usage
from therapy.observability import clock
from therapy.observability.capture import AttemptHandle, capture_service
from therapy.observability.interactions import (
    InteractionError,
    InteractionRequest,
    InteractionResponse,
    JsonValue,
    Message,
    require_json_object,
)
from therapy.observability.logging import emit_event
from therapy.observability.model import (
    InteractionEventKind,
    InteractionOperation,
    Provider,
    normalize_enum,
)

logger = logging.getLogger(__name__)


class _ObserverInitializer(Protocol):
    """Typed constructor seam for Pipecat's partially annotated observer."""

    def __call__(self, observer: BaseObserver) -> None: ...


class _OpenAICompatService(Protocol):
    """Typed view of pipecat services whose terminal chunk is worth keeping."""
    async def get_chat_completions(
        self, context: LLMContext
    ) -> AsyncStream[ChatCompletionChunk]: ...


class WireTerminal(TypedDict):
    """The provider stream's declared ending, as read off the wire.

    Empty completions at the cap read `finish_reason="length"` here;
    the frame seam alone cannot tell that from a completed turn.
    """

    finish_reason: str | None
    completion_tokens: int | None
    prompt_tokens: int | None


class _WatchedChunkStream:
    """Delegates a vendor chunk stream while observing terminal fields.

    The vendor loop reads only `delta.content`; the `finish_reason` of the final
    choice and the terminal `usage` chunk pass through it unseen. This wrapper
    records them as the chunk stream closes. It deliberately does not subclass
    the SDK stream: it only needs `__aiter__` + `close`, which the consumer
    (`BaseOpenAILLMService._process_context`) uses.
    """

    def __init__(
        self,
        inner: AsyncIterable[ChatCompletionChunk],
        on_terminal: Callable[[WireTerminal], None],
    ) -> None:
        self._inner = inner
        self._on_terminal = on_terminal

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self._watch()

    async def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            await close()

    async def aclose(self) -> None:
        aclose = getattr(self._inner, "aclose", None)
        if aclose is not None:
            await aclose()

    async def _watch(self) -> AsyncIterator[ChatCompletionChunk]:
        finish_reason: str | None = None
        completion_tokens: int | None = None
        prompt_tokens: int | None = None
        async for chunk in self._inner:
            if chunk.choices:
                candidate = chunk.choices[0].finish_reason
                if candidate is not None:
                    finish_reason = candidate
            if chunk.usage is not None:
                completion_tokens = chunk.usage.completion_tokens
                prompt_tokens = chunk.usage.prompt_tokens
            yield chunk
        self._on_terminal(
            WireTerminal(
                finish_reason=finish_reason,
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
            )
        )


class WireTerminalCapture:
    """Mixin: records each generation's wire terminal on the service instance.

    The observation seam reads `wire_terminal` at the LLM end frame, so it has
    the provider's own account of how the completion ended instead of a
    hardcoded string. Apply before the pipecat service class in the MRO.
    """

    wire_terminal: WireTerminal | None = None

    async def get_chat_completions(self, context: LLMContext) -> AsyncStream[ChatCompletionChunk]:
        stream = await cast("_OpenAICompatService", super()).get_chat_completions(context)

        def _finish(terminal: WireTerminal) -> None:
            self.wire_terminal = terminal

        return cast(AsyncStream[ChatCompletionChunk], _WatchedChunkStream(stream, _finish))


class TaskTelemetry(TypedDict):
    """Telemetry options passed to the pinned Pipecat worker surface."""

    enable_tracing: bool
    enable_turn_tracking: bool
    conversation_id: str
    observers: list[BaseObserver]


def _runtime_value(value: object) -> object:
    """Erase incomplete third-party hints before runtime boundary checks."""
    return value


def _initialize_observer(observer: BaseObserver) -> None:
    """Invoke the validated no-argument BaseObserver constructor."""
    initializer: object | None = None
    for base in BaseObserver.__mro__:
        candidate = _runtime_value(vars(base).get("__init__"))
        if callable(candidate):
            initializer = candidate
            break
    if not callable(initializer):
        raise TypeError("Pipecat BaseObserver constructor is not callable")
    cast(_ObserverInitializer, initializer)(observer)


def _context_messages(
    frame: LLMContextFrame,
) -> tuple[str, list[dict[str, JsonValue]]]:
    """Exact system instructions + ordered messages from a context frame."""
    context = frame.context
    messages: list[dict[str, JsonValue]] = []
    getter = getattr(context, "get_messages", None)
    raw_value = _runtime_value(
        getter() if callable(getter) else getattr(context, "messages", [])
    )
    system = ""
    raw = (
        cast(Sequence[object], raw_value) if isinstance(raw_value, list | tuple) else ()
    )
    is_note = getattr(context, "is_note", None)
    for item in raw:
        # A request-only note (the voice-tone reading) goes to the model and
        # into no copy of the request: not the journal, not a span.
        if callable(is_note) and is_note(item):
            continue
        item_value = _runtime_value(item)
        entry: dict[str, JsonValue]
        if isinstance(item_value, dict):
            raw_item = cast(dict[object, object], item_value)
            if not all(isinstance(key, str) for key in raw_item):
                raise TypeError("Pipecat message field names must be strings")
            entry = require_json_object(
                cast(dict[str, object], raw_item), "pipecat.context.message"
            )
        else:  # provider-specific message objects
            entry = {
                "role": str(getattr(item_value, "role", "unknown")),
                "content": str(getattr(item_value, "content", item_value)),
            }
        if entry.get("role") == "system" and not system:
            content = entry.get("content", "")
            system = content if isinstance(content, str) else str(content)
        messages.append(entry)
    explicit_system = getattr(context, "system", None)
    if isinstance(explicit_system, str) and explicit_system:
        system = explicit_system
    return system, messages


def _message_content(message: dict[str, JsonValue]) -> str:
    """Render one canonical text field without weakening native capture."""
    content = message.get("content")
    return content if isinstance(content, str) else str(content)


def _context_turn_ids(frame: LLMContextFrame) -> tuple[str, ...]:
    """Normalize an owned turn-ID tuple, rejecting the whole tuple if malformed."""
    raw = _runtime_value(frame.metadata.get("therapy.client_turn_ids", ()))
    if not isinstance(raw, tuple):
        return ()
    turn_ids: list[str] = []
    for value in cast(tuple[object, ...], raw):
        if not isinstance(value, str):
            return ()
        try:
            turn_ids.append(str(uuid.UUID(value)))
        except ValueError:
            return ()
    return tuple(turn_ids)


class InteractionCaptureObserver(BaseObserver):
    """Owned provider-attempt/stream capture for the realtime reply boundary.

    Snapshots processed requests, journals response starts, appends ordered
    deltas, and reaches an explicit terminal: success, or `incomplete` on
    interruption/cancel/end. Worker observer notifications may be queued.
    """

    def __init__(
        self,
        llm_service: object,
        *,
        session_id: str | None,
        provider: str,
        requested_model: str,
        route_id: str = "",
        language: str = "unknown",
        pc_id: str | None = None,
    ) -> None:
        _initialize_observer(self)
        self._route_id = route_id
        self._llm = llm_service
        self._session_id = session_id
        self._pc_id = pc_id
        self._provider = normalize_enum(provider, Provider, Provider.UNKNOWN)
        self._requested_model = requested_model
        self._language = language
        self._pending_request: (
            tuple[str, list[dict[str, JsonValue]], tuple[str, ...]] | None
        ) = None
        self._handle: AttemptHandle | None = None
        self._completion_parts: list[str] = []
        self._failure: InteractionError | None = None

    async def on_process_frame(self, data: FrameProcessed) -> None:
        if (
            data.processor is not self._llm
            or data.direction != FrameDirection.DOWNSTREAM
            or not isinstance(data.frame, LLMContextFrame)
        ):
            return
        self._pending_request = None
        from therapy.observability.capture_policy import active_metadata_capture

        if active_metadata_capture.get() is not None:
            return
        try:
            system, messages = _context_messages(data.frame)
            self._pending_request = (system, messages, _context_turn_ids(data.frame))
        except Exception as exc:
            self._handle_capture_error(exc)

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        from therapy.observability.capture_policy import active_metadata_capture

        if active_metadata_capture.get() is not None:
            return
        try:
            if (
                isinstance(frame, LLMFullResponseStartFrame)
                and data.source is self._llm
            ):
                await self._start_attempt()
            elif (
                isinstance(frame, LLMTextFrame)
                and data.source is self._llm
                and self._handle is not None
            ):
                self._completion_parts.append(frame.text)
                await self._handle.record_event(
                    InteractionEventKind.STREAM_DELTA, {"delta": frame.text}
                )
            elif (
                isinstance(frame, ErrorFrame)
                and data.source is self._llm
                and self._handle is not None
            ):
                self._failure = _attempt_failure(frame)
            elif (
                isinstance(frame, LLMFullResponseEndFrame) and data.source is self._llm
            ):
                await self._finish()
            elif isinstance(frame, InterruptionFrame) and self._llm in (
                data.source,
                data.destination,
            ):
                # Only an interruption that passes through the model stops it
                # (pushed into it, or queued into it and passed on); copies sent
                # elsewhere, like the user aggregator's upstream one, do not.
                await self._finish_incomplete("barge_in")
            elif isinstance(frame, CancelFrame | EndFrame):
                await self._finish_incomplete("pipeline_stopped")
        except Exception as exc:
            self._handle_capture_error(exc)

    def _handle_capture_error(self, exc: Exception) -> None:
        """Surface runtime gaps, but propagate capture-unavailable/evaluation errors."""
        from therapy.observability.capture import CaptureUnavailable
        from therapy.observability.model import CaptureMode

        service = capture_service()
        if isinstance(exc, CaptureUnavailable) or (
            service is not None and service.mode is CaptureMode.EVALUATION
        ):
            raise exc
        emit_event(
            "capture_degraded",
            severity=logging.ERROR,
            component="llm",
            operation="reply",
            outcome="error",
            error_type=type(exc).__name__,
            rate_limited=True,
        )

    async def _start_attempt(self) -> None:
        if self._handle is not None:
            return
        pending, self._pending_request = self._pending_request, None
        service = capture_service()
        if pending is None or service is None:
            return
        system, raw_messages, turn_ids = pending
        provider_messages: list[JsonValue] = [message for message in raw_messages]
        request = InteractionRequest(
            system_instructions=system,
            messages=tuple(
                Message(
                    role=str(m.get("role", "unknown")),
                    content=_message_content(m),
                )
                for m in raw_messages
            ),
        )
        self._completion_parts = []
        self._failure = None
        self._handle = await service.start_attempt(
            operation=InteractionOperation.REPLY,
            provider=self._provider,
            requested_model=self._requested_model,
            request=request,
            provider_request={
                **({"route_id": self._route_id} if self._route_id else {}),
                "model": self._requested_model,
                "messages": provider_messages,  # exact context as supplied
                "stream": True,
                "capture_seam": "pipecat-frame-boundary",
            },
            language=self._language,
            modality="voice",
            session_id=self._session_id,
            client_turn_id=turn_ids[0] if len(turn_ids) == 1 else None,
            pc_id=self._pc_id,
        )

    async def _finish(self) -> None:
        handle, self._handle = self._handle, None
        failure, self._failure = self._failure, None
        if handle is None:
            return
        if failure is not None:
            await handle.fail(
                failure,
                {
                    "capture_seam": "pipecat-frame-boundary",
                    "delta_count": len(self._completion_parts),
                },
                finish_class="rate_limit" if failure.http_status == 429 else "provider_error",
            )
            return
        completion = "".join(self._completion_parts)
        await handle.succeed(
            InteractionResponse(
                messages=(Message(role="assistant", content=completion),),
                completion=completion,
                finish_reason="end_turn",
            ),
            native_terminal={
                "capture_seam": "pipecat-frame-boundary",
                "delta_count": len(self._completion_parts),
            },
        )

    async def _finish_incomplete(self, reason: str) -> None:
        self._pending_request = None
        self._failure = None
        handle, self._handle = self._handle, None
        if handle is None:
            return
        await handle.incomplete(reason)


class MetricsFrameAdapter(BaseObserver):
    """Translate Pipecat `MetricsFrame` payloads to owned instruments.

    Pipecat emits usage frames when the pipeline enables `enable_usage_metrics`.
    Values that owned code already represents (the TTFAMonitor broad event)
    are recorded here exactly once as histograms. Processor class names map
    to a bounded component set.
    """

    # Pipecat names its services `<Vendor><KIND>Service`, and the KIND is the
    # only part that says which stage a measurement belongs to. Reading it by
    # substring does not work in either case: "MultilingualWhisperSTTService"
    # contains "tts" (whispers-tts-ervice) and, capitalised, contains "TTS"
    # inside "STTService" for the same reason. A containment check therefore
    # filed every STT measurement under `tts` and left the `stt` hint dead --
    # which is why `stage="stt"` had no data while `tts` carried STT decode
    # time, `therapy_tts_realtime_factor` and `therapy_tts_synthesis_seconds`.
    # The kind is read from the name's structure instead, anchored at the end.
    # `Service` is optional so a processor named for its kind alone still
    # classifies; the anchor is what does the work. "MultilingualWhisperSTTService"
    # does contain "TTS" (at "S-TTS-ervice"), but only "STT" is followed by an
    # optional "Service" and then the end of the name, so the match is unambiguous.
    _SERVICE_KIND = re.compile(r"(STT|TTS|LLM)(?:Service)?\d*$")
    # Fallbacks for processors that are not named `...Service`. These are
    # vendor names, which cannot collide with a kind token the way the kinds
    # collide with each other.
    _COMPONENT_HINTS = (
        ("whisper", "stt"),
        ("kokoro", "tts"),
        ("llm", "llm"),
    )

    def __init__(
        self,
        provider: str | None = None,
        *,
        account_id: str = "default",
        model: str | None = None,
        credential_ref: str | None = None,
        route_id: str = "",
    ) -> None:
        _initialize_observer(self)
        self._provider = normalize_enum(provider, Provider, Provider.UNKNOWN).value if provider else _env_provider()
        self._account_id = account_id
        self._model = model
        self._credential_ref = credential_ref
        self._route_id = route_id
        self._tts_audio_seconds = 0.0
        self._tts_processing_seconds = 0.0
        self._tts_started_at: float | None = None

    def _component(self, processor: str) -> str:
        # Pipecat appends "#N" to tell instances of one class apart.
        name = processor.split("#", 1)[0]
        kind = self._SERVICE_KIND.search(name)
        if kind is not None:
            return kind.group(1).lower()
        lowered = name.lower()
        for hint, component in self._COMPONENT_HINTS:
            if hint in lowered:
                return component
        return "unknown"

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        source_component = self._component(type(data.source).__name__)
        if isinstance(frame, TTSStartedFrame) and source_component == "tts":
            self._tts_started_at = clock.now()
        elif isinstance(frame, TTSStoppedFrame) and source_component == "tts":
            self._tts_started_at = None
        elif isinstance(frame, ErrorFrame):
            processor = getattr(frame, "processor", None)
            error_component = self._component(type(processor).__name__)
            if error_component == "unknown":
                error_component = source_component
            if error_component == "tts":
                from therapy.observability.telemetry import record_metric

                if self._tts_started_at is None:
                    # The error arrived without a started frame ahead of it, so
                    # there is no interval to report -- not a zero-length one,
                    # which would drag the synthesis histogram down with a
                    # request that was never observed starting. Nor is it a
                    # clock refusal: the clock was never asked.
                    elapsed = None
                    refused = False
                else:
                    elapsed = clock.measure(self._tts_started_at)
                    refused = elapsed is None
                record_metric(
                    "therapy_tts_requests_total",
                    1,
                    {"language_group": "unknown", "outcome": "error"},
                )
                # The failed request is counted above whatever the clock did;
                # only how long it had been synthesising is withheld.
                if refused:
                    clock.record_clock_refusal()
                elif elapsed is not None:
                    record_metric(
                        "therapy_tts_synthesis_seconds",
                        elapsed,
                        {"language_group": "unknown", "outcome": "error"},
                    )
                self._tts_started_at = None
        elif isinstance(frame, TTSAudioRawFrame) and source_component == "tts":
            sample_rate = max(1, int(getattr(frame, "sample_rate", 0) or 0))
            channels = max(1, int(getattr(frame, "num_channels", 1) or 1))
            self._tts_audio_seconds += len(frame.audio) / (sample_rate * channels * 2)
        elif isinstance(frame, BotStoppedSpeakingFrame) and self._tts_audio_seconds > 0:
            from therapy.observability.telemetry import record_metric

            record_metric(
                "therapy_tts_realtime_factor",
                self._tts_processing_seconds / self._tts_audio_seconds,
                {"language_group": "unknown", "outcome": "success"},
            )
            self._tts_audio_seconds = 0.0
            self._tts_processing_seconds = 0.0
        if not isinstance(frame, MetricsFrame):
            return
        from therapy.observability.telemetry import record_metric

        for item in frame.data:
            processor = getattr(item, "processor", "") or ""
            component = self._component(processor)
            try:
                if isinstance(item, TTFBMetricsData):
                    if component == "llm":
                        record_metric(
                            "therapy_llm_time_to_first_token_seconds",
                            item.value,
                            {
                                "provider": self._provider,
                                "operation": "reply",
                                "outcome": "success",
                            },
                        )
                    elif (
                        component == "tts"
                        and processor == data.source.name
                        # Pipecat's startup seed has a zero value and no model.
                        and (item.value != 0.0 or item.model is not None)
                    ):
                        record_metric(
                            "therapy_tts_time_to_first_audio_seconds",
                            item.value,
                            {"language_group": "unknown", "outcome": "success"},
                        )
                elif isinstance(item, TTFAMetricsData):
                    # TTFAMonitor is the single TTFA producer (honest
                    # cold/warm labeling); recording here double-counted.
                    pass
                elif isinstance(item, LLMUsageMetricsData):
                    # The observer sees each push as the same frame travels downstream.
                    if processor != data.source.name or data.direction is not FrameDirection.DOWNSTREAM:
                        continue
                    usage = item.value
                    input_tokens: int = getattr(usage, "prompt_tokens", 0) or 0
                    output_tokens: int = getattr(usage, "completion_tokens", 0) or 0
                    cache_creation_tokens: int = getattr(usage, "cache_creation_input_tokens", 0) or 0
                    cache_read_tokens: int = getattr(usage, "cache_read_input_tokens", 0) or 0
                    active_ref = getattr(data.source, "active_credential_ref", self._credential_ref)
                    report = LLMUsageReport(
                        account_id=self._account_id,
                        purpose="chat",
                        provider=self._provider,
                        model=self._model or item.model or "",
                        credential_ref=active_ref if isinstance(active_ref, str) or active_ref is None else self._credential_ref,
                        route_id=self._route_id,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cache_creation_tokens=cache_creation_tokens,
                        cache_read_tokens=cache_read_tokens,
                    )
                    asyncio.get_running_loop().run_in_executor(None, report_llm_usage, report)
                    record_metric(
                        "therapy_llm_input_tokens_total",
                        input_tokens,
                        {"provider": self._provider, "operation": "reply"},
                    )
                    record_metric(
                        "therapy_llm_output_tokens_total",
                        output_tokens,
                        {"provider": self._provider, "operation": "reply"},
                    )
                elif isinstance(item, TTSUsageMetricsData):
                    record_metric(
                        "therapy_tts_requests_total",
                        1,
                        {"language_group": "unknown", "outcome": "success"},
                    )
                    record_metric(
                        "therapy_tts_characters_total",
                        item.value,
                        {"language_group": "unknown"},
                    )
                elif isinstance(item, ProcessingMetricsData) and component != "unknown":
                    # Per-turn stage attribution used to be read off these
                    # too, by matching a third-party processor's class name to
                    # a stage. It named only the processors Pipecat happens to
                    # time, carried no turn identity, and so could not add up
                    # to a turn's wait — `TurnClock` in the pipeline owns that
                    # now and is the sole producer of the stage histogram.
                    # Synthesis time stays here: it is Kokoro's own report of
                    # its own work, which nothing on our side can measure.
                    if component == "tts":
                        self._tts_processing_seconds += item.value
                        record_metric(
                            "therapy_tts_synthesis_seconds",
                            item.value,
                            {"language_group": "unknown", "outcome": "success"},
                        )
            except Exception:
                continue  # metric translation must never disturb the pipeline


def mark_tts_degraded(reason: str) -> None:
    """Report the shared synthesizer as degraded on the health surface."""
    from therapy.observability.health import ComponentState, registry
    from therapy.observability.model import Component

    registry().set_state(Component.TTS, ComponentState.DEGRADED, reason)


def _env_provider() -> str:
    import os

    # bounded: raw env input never becomes a label (audit H-02)
    return normalize_enum(
        os.environ.get("THERAPY_LLM", "anthropic"), Provider, Provider.UNKNOWN
    ).value


_PRIVATE_PROVIDER_REQUEST = ContextVar("provider_request_has_private_notes", default=False)


class _PrivateProviderLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        from therapy.observability.capture_policy import active_metadata_capture

        return not _PRIVATE_PROVIDER_REQUEST.get() and active_metadata_capture.get() is None


_PRIVATE_PROVIDER_LOGS = _PrivateProviderLogFilter()


type ProviderDenied = InferenceRouteUnavailable | ProviderQuotaOrAuthError


def _provider_denial(error: ErrorFrame) -> ProviderDenied | None:
    exc = error.exception
    if isinstance(exc, (InferenceRouteUnavailable, ProviderQuotaOrAuthError)):
        return exc
    if exc is not None and isinstance(exc.__cause__, InferenceRouteUnavailable):
        return exc.__cause__
    if exc is not None:
        denial = denial_from_exception(exc)
        if denial is not None:
            return denial
    response = getattr(exc, "response", None)
    if isinstance(response, httpx.Response):
        return denial_from_response(response)
    status = getattr(exc, "status_code", None)
    if status is None:
        match = re.search(r"(?:HTTP |Error code: )(401|402|403|429)\b", error.error)
        status = int(match.group(1)) if match else None
    if status == 401 or status == 402 or status == 403 or status == 429:
        return ProviderQuotaOrAuthError(status)
    return None


#: ErrorFrame metadata that keeps the failure's class and HTTP status after the
#: exception itself is dropped for privacy.
_ERROR_TYPE = "therapy.error_type"
_ERROR_STATUS = "therapy.error_status"


def _attempt_failure(error: ErrorFrame) -> InteractionError:
    status = error.metadata.get(_ERROR_STATUS, getattr(error.exception, "status_code", None))
    status = status if type(status) is int else None
    error_type = error.metadata.get(_ERROR_TYPE) or type(error.exception or error).__name__
    return InteractionError(status, error_type, str(status) if status else None, None, 0, None)


async def _observe_provider_failure(
    service: object,
    observer: InteractionCaptureObserver,
    error: ErrorFrame,
) -> None:
    """Deliver a sanitized ErrorFrame through the same ordered observer queue
    (`WorkerObserver`) as `LLMFullResponseStartFrame` and `LLMFullResponseEndFrame`
    so a slow journal open never races past failure recording."""
    target_observer = getattr(service, "_observer", None)
    if target_observer is None or not callable(getattr(target_observer, "on_push_frame", None)):
        target_observer = observer
    clock_obj = getattr(service, "_clock", None)
    get_time = getattr(clock_obj, "get_time", None)
    raw_ts = get_time() if callable(get_time) else 0
    timestamp = raw_ts if isinstance(raw_ts, int) else 0
    await cast(BaseObserver, target_observer).on_push_frame(
        FramePushed(
            source=cast(Any, service),
            destination=cast(Any, service),
            frame=error,
            direction=FrameDirection.UPSTREAM,
            timestamp=timestamp,
        )
    )


def _sanitize_provider_errors(
    service: object,
    on_provider_denied: Callable[[ProviderDenied], Awaitable[str]] | None,
    *,
    on_error: Callable[[ErrorFrame], Awaitable[None]] | None = None,
) -> None:
    emit = getattr(service, "push_error_frame", None)
    push = getattr(service, "push_frame", None)
    if not callable(emit) or not callable(push):
        return
    emit_error = cast(Callable[[ErrorFrame], Awaitable[None]], emit)
    handled: ContextVar[bool] = ContextVar("provider_denial_handled", default=False)
    process = getattr(service, "process_frame", None)
    target = cast(Any, service)

    async def error_frame(error: ErrorFrame) -> None:
        denial = _provider_denial(error)
        status = getattr(error.exception, "status_code", None)
        if type(status) is not int and isinstance(denial, ProviderQuotaOrAuthError):
            status = denial.status
        if error.exception is not None:
            error.metadata[_ERROR_TYPE] = type(error.exception).__name__
        elif denial is not None:
            error.metadata[_ERROR_TYPE] = type(denial).__name__
        error.metadata[_ERROR_STATUS] = status
        error.error = (
            f"LLM provider returned HTTP {status}"
            if type(status) is int and 400 <= status <= 599
            else "LLM provider request failed"
        )
        error.exception = None
        if denial is not None and on_provider_denied is not None:
            if not handled.get():
                handled.set(True)
                text = await on_provider_denied(denial)
                await target.push_frame(LLMFullResponseStartFrame())
                if on_error is not None:
                    await on_error(error)
                await target.push_frame(LLMTextFrame(text))
            return
        await emit_error(error)

    target.push_error_frame = error_frame
    if callable(process):
        handle = cast(Callable[[Frame, FrameDirection], Awaitable[None]], process)

        async def process_frame(frame: Frame, direction: FrameDirection) -> None:
            token = handled.set(False)
            try:
                await handle(frame, direction)
            finally:
                handled.reset(token)

        target.process_frame = process_frame


def _record_completion_timeouts(
    service: object, on_error: Callable[[ErrorFrame], Awaitable[None]]
) -> None:
    """Pipecat catches httpx.TimeoutException on LLM streams and invokes
    `on_completion_timeout` (async task, no ErrorFrame) right before pushing
    `LLMFullResponseEndFrame`; enqueue the failure on the ordered observer queue
    before `LLMFullResponseEndFrame` so the attempt fails instead of journaling
    as a success."""
    call_handler = getattr(service, "_call_event_handler", None)
    if not callable(call_handler):
        return
    base_call = cast(Callable[..., Awaitable[None]], call_handler)

    async def call_event_handler(
        event_name: str, *args: Any, **kwargs: Any
    ) -> None:
        if event_name == "on_completion_timeout":
            frame = ErrorFrame(error="LLM provider request timed out")
            frame.metadata[_ERROR_TYPE] = "TimeoutException"
            await on_error(frame)
        await base_call(event_name, *args, **kwargs)

    cast(Any, service)._call_event_handler = call_event_handler


def _exclude_request_notes_from_provider_telemetry(llm_service: object) -> None:
    process = getattr(llm_service, "_process_context", None)
    untraced = getattr(process, "__wrapped__", None)
    process_frame = getattr(llm_service, "process_frame", None)
    if not all(map(callable, (process, untraced, process_frame))):
        return

    traced_call = cast(Callable[..., Awaitable[object]], process)
    raw_call = cast(Callable[..., Awaitable[object]], untraced)
    handle_frame = cast(Callable[[Frame, FrameDirection], Awaitable[None]], process_frame)
    for name in ("anthropic._base_client", "openai._base_client", "anthropic._streaming", "openai._streaming"):
        logging.getLogger(name).addFilter(_PRIVATE_PROVIDER_LOGS)

    def public_messages(context: LLMContext) -> list[LLMContextMessage]:
        is_note = getattr(context, "is_note", None)
        messages = context.get_messages()
        return [item for item in messages if not is_note(item)] if callable(is_note) else messages

    async def request(context: LLMContext, *args: Any, **kwargs: Any) -> object:
        if len(public_messages(context)) == len(context.get_messages()):
            return await traced_call(context, *args, **kwargs)
        token = _PRIVATE_PROVIDER_REQUEST.set(True)
        try:
            return await raw_call(llm_service, context, *args, **kwargs)
        finally:
            _PRIVATE_PROVIDER_REQUEST.reset(token)

    async def handle(frame: Frame, direction: FrameDirection) -> None:
        # OpenAI-compatible services report the error in process_frame after
        # _process_context unwinds. Anthropic reports inside _process_context.
        if not isinstance(frame, LLMContextFrame):
            await handle_frame(frame, direction)
            return
        context = frame.context
        token = _PRIVATE_PROVIDER_REQUEST.set(len(public_messages(context)) != len(context.get_messages()))
        try:
            await handle_frame(frame, direction)
        finally:
            _PRIVATE_PROVIDER_REQUEST.reset(token)

    service = cast(Any, llm_service)
    service._process_context = request
    service.process_frame = handle

    adapter_factory = getattr(llm_service, "get_llm_adapter", None)
    if callable(adapter_factory):
        adapter: Any = adapter_factory()
        log_messages = cast(Callable[[LLMContext], object], adapter.get_messages_for_logging)

        def messages_for_logging(context: LLMContext) -> object:
            public = public_messages(context)
            if len(public) != len(context.get_messages()):
                return log_messages(LLMContext(messages=public))
            return log_messages(context)

        adapter.get_messages_for_logging = messages_for_logging


def build_task_telemetry(
    llm_service: object,
    *,
    session_id: str | None,
    pc_id: str,
    provider: str | None = None,
    model: str | None = None,
    route_id: str = "",
    account_id: str = "default",
    credential_ref: str | None = None,
    on_provider_denied: Callable[[ProviderDenied], Awaitable[str]] | None = None,
) -> TaskTelemetry:
    """`PipelineWorker` telemetry kwargs (pinned 1.5.0 parameter surface).

    Tracing/turn tracking activate only when the owned global provider is
    installed (`therapy.observability.telemetry.initialize`); the audited
    `pipecat`/`pipecat.turn` scopes then route to the restricted exporter
    via the default-deny processor. Pipecat's own `setup_tracing()` is
    never called. The conversation ID is a fresh telemetry ID, never the
    product session ID. `pc_id` labels each reply attempt with the connection
    it answers.
    """
    import os

    from therapy.observability.telemetry import state

    provider = provider or os.environ.get("THERAPY_LLM", "anthropic")
    requested_model = model or os.environ.get("THERAPY_LLM_MODEL") or {
        "anthropic": llm_defaults.ANTHROPIC_MODEL,
        "openrouter": llm_defaults.OPENROUTER_MODEL,
        "openai_compatible": "gpt-4o-mini",
    }.get(provider, llm_defaults.OLLAMA_MODEL)
    observer = InteractionCaptureObserver(
        llm_service,
        session_id=session_id,
        pc_id=pc_id,
        provider=provider,
        route_id=route_id,
        requested_model=requested_model,
    )
    async def observe_error(error: ErrorFrame) -> None:
        await _observe_provider_failure(llm_service, observer, error)

    _exclude_request_notes_from_provider_telemetry(llm_service)
    _sanitize_provider_errors(
        llm_service, on_provider_denied, on_error=observe_error
    )
    _record_completion_timeouts(llm_service, observe_error)
    tracing = state().enabled
    return {
        "enable_tracing": tracing,
        "enable_turn_tracking": tracing,
        "conversation_id": f"tele-{uuid.uuid4().hex}",
        "observers": [observer, MetricsFrameAdapter(
            provider, account_id=account_id, model=requested_model,
            credential_ref=credential_ref, route_id=route_id,
        )],
    }
