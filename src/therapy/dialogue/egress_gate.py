"""Candidate-bound egress holdback gate for guarded streaming replies.

Decouples internal LLM streaming and bounded 1-chunk speculative synthesis
(held privately in RAM) from outbound client-visible release events. Supports
both whole-draft holdback (``whole``) and two-stage prefix release
(``prefix_g2``) without coupling to transport or media pipeline internals.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import uuid
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Final, Literal, cast

from therapy.dialogue.dispatch import (
    ReplyDispatch,
    ReplyDispatchRefresh,
    abort_draft_prefix,
    direct_reply_missing_qualifiers,
    direct_reply_requires_qualification,
    draft_prefix_aborters,
    has_prefix_qualification,
    invoke_dispatch_refresh,
    missing_draft_prefix_aborters,
    prefix_qualifiers,
    qualify_reply,
    qualify_reply_prefix,
    record_draft_prefix_aborters,
    refresh_accepts_attempt,
    reply_dispatch_scope,
    reply_fallback,
    reply_qualifiers,
    unavailable_reply,
)
from therapy.dialogue.language_choice import SUPPORTED_LANGUAGES, label_language
from therapy.extensions import (
    InferenceRouteUnavailable,
    ProviderQuotaOrAuthError,
    ReplyQualification,
    TTSUsageDisposition,
)
from therapy.observability.context import reply_milestone, reply_timing_scope
from therapy.perception.stt import DEFAULT_LANGUAGE, clamp_language
from therapy.speech.chunking import MIN_TAIL_CHARS, tts_tail_coalesce_enabled

MAX_SPECULATIVE_CHARS = 350
_PREFIX_CHECK_STRIDE_CHARS = 80
_STREAM_CLOSE_GRACE_S = 0.5
_DISPOSITION_CALLBACK_TIMEOUT_S = 0.5
_CANCEL_SETTLE_GRACE_S = 0.005
_CANCELLED_TASKS: weakref.WeakSet[asyncio.Task[object]] = weakref.WeakSet()
_DETACHED_CLEANUP_TASKS: set[asyncio.Future[object]] = set()
_SENTENCE_END_CHARS = frozenset(".!?。！？\n")
_CLAUSE_CHECK_CHARS = frozenset(".!?。！？,;:—\n")
#: Words whose trailing period does not end a sentence.
SENTENCE_ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {
        "dr", "dra", "mr", "mrs", "ms", "mx", "prof", "profa", "sr", "sra", "srta", "jr",
        "st", "sta", "sto", "ud", "uds", "vd", "vds", "dña", "lic", "lda", "ldo", "ing",
        "eng", "arq", "pe", "mt", "ft", "av", "ave", "rd", "blvd", "gen", "col", "lt",
        "sgt", "capt", "gov", "sen", "rep", "pres", "hon", "rev", "dept", "corp", "inc",
        "ltd", "ltda", "co", "cia", "cía", "fig", "figs", "vol", "vols", "ch", "pp", "pg",
        "pág", "pag", "núm", "num", "tel", "ext", "ed", "sept", "vs", "etc", "approx",
        "aprox", "cf", "e.g", "i.e", "p.ej", "p.ex", "a.m", "p.m", "psic", "mtro", "mtra",
        "lcdo", "lcda", "avda", "sres", "sras", "dres", "dras", "dpto", "depto", "univ",
    }
)


def word_before_period(prefix: str) -> str:
    """Return the token immediately preceding a period, stripped of opening punctuation."""
    words = prefix.split()
    return words[-1].lstrip("(\"'¿¡“‘«") if words else ""


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _join_prefix_and_tail(prefix: str, tail: str) -> str:
    left = prefix.rstrip()
    right = tail.strip()
    if not left:
        return right
    if not right:
        return left
    return f"{left} {right}"


@dataclass(frozen=True, slots=True)
class SpeculativeBinding:
    """Immutable identity binding a private RAM audio chunk to one candidate."""

    attempt_id: str
    text_sha256: str
    voice: str
    language: str
    route_stamp: str
    policy_revision: str


@dataclass(frozen=True, slots=True)
class SpeculativeTTSRequest:
    """Bounded 1-chunk speculative synthesis request (zero unverified next_text)."""

    binding: SpeculativeBinding
    text: str
    voice: str
    language: str
    previous_text: str | None = None


@dataclass(frozen=True, slots=True)
class GateRuntimeState:
    """Current speech/route/claim runtime state rechecked before release."""

    voice: str
    language: str
    route_stamp: str
    policy_revision: str
    claim_valid: bool = True
    route_valid: bool = True


@dataclass(frozen=True, slots=True)
class ReleaseSegment:
    """One verified segment cleared for outbound delivery."""

    text: str
    segment_index: int
    attempt: Literal[1, 2]
    attempt_id: str
    pcm: bytes | None = None
    disposition: TTSUsageDisposition | None = None
    is_final: bool = False
    safety_action: bool = False
    previous_text: str | None = None


@dataclass(frozen=True, slots=True)
class DiscardSpeculative:
    """Notification that a private speculative RAM chunk was discarded."""

    binding: SpeculativeBinding
    reason: str
    disposition: Literal["speculative_discarded"] = "speculative_discarded"


@dataclass(frozen=True, slots=True)
class ReleaseComplete:
    """Terminal completion event after at least one segment was released."""

    text: str
    attempt: Literal[1, 2]
    truncated: bool = False
    reason: str | None = None
    safety_action: bool = False


@dataclass(frozen=True, slots=True)
class FallbackReply:
    """Terminal fallback reply emitted only when zero segments were released."""

    text: str
    reason: str
    safety_action: bool = False


type EgressEvent = ReleaseSegment | DiscardSpeculative | ReleaseComplete | FallbackReply
type SpeculativeDispositionCallback = Callable[
    [SpeculativeBinding, Literal["speculative_delivered", "speculative_discarded"]],
    Awaitable[None] | None,
]
type ReleaseConfirmer = Callable[[str, int], Awaitable[bool] | bool]
type RuntimeStateProvider = Callable[[], GateRuntimeState | Awaitable[GateRuntimeState]]
type SpeculativeSynthesizer = Callable[[SpeculativeTTSRequest], Awaitable[bytes | None]]
type SpeechBoundaryFactory = Callable[[], Callable[[str], int]]
type AttemptStreamer = Callable[[ReplyDispatch], AsyncIterator[str]]
type TailGenerator = Callable[[ReplyDispatch], Awaitable[str] | AsyncIterator[str]]


class _ClauseAccumulator:
    """Incremental boundary detector for synchronous prefix checks and S1 splits."""

    def __init__(self, speech_boundary: SpeechBoundaryFactory | None = None) -> None:
        self._boundary = speech_boundary() if speech_boundary else None
        self._buffer = ""
        self._checked_len = 0

    @property
    def buffer(self) -> str:
        return self._buffer

    def feed(self, delta: str) -> bool:
        """Append ``delta`` and report whether a lexical prefix check is due."""
        if not delta:
            return False
        self._buffer += delta
        new_slice = self._buffer[self._checked_len :]
        if (
            any(ch in _CLAUSE_CHECK_CHARS for ch in new_slice)
            or len(new_slice) >= _PREFIX_CHECK_STRIDE_CHARS
        ):
            self._checked_len = len(self._buffer)
            return True
        return False

    def pop_first_sentence(self) -> tuple[str, str] | None:
        """Return ``(sentence, remainder)`` once a complete sentence boundary appears."""
        text = self._buffer
        if self._boundary is not None:
            cut = self._boundary(text)
            if not cut:
                return None
            self._buffer = text[cut:]
            self._checked_len = 0
            return text[:cut].strip(), self._buffer
        n = len(text)
        for idx, ch in enumerate(text):
            if ch not in _SENTENCE_END_CHARS:
                continue
            if ch == ".":
                prev_ch = text[idx - 1] if idx > 0 else ""
                next_ch = text[idx + 1] if idx + 1 < n else ""
                if prev_ch == "." or next_ch == ".":
                    continue
                if prev_ch.isdigit() and next_ch.isdigit():
                    continue
                if prev_ch.isdigit() and not next_ch and text[:idx].strip().isdigit():
                    continue
                if next_ch and not next_ch.isspace():
                    continue
                if word_before_period(text[:idx]).lower() in SENTENCE_ABBREVIATIONS:
                    continue
            elif ch in ("!", "?"):
                next_ch = text[idx + 1] if idx + 1 < n else ""
                if next_ch and not next_ch.isspace() and next_ch not in ("!", "?"):
                    continue
            candidate = text[: idx + 1].strip()
            if not candidate:
                continue
            remainder = text[idx + 1 :]
            self._buffer = remainder
            self._checked_len = 0
            return candidate, remainder
        return None


@dataclass(slots=True)
class _SpeculativeSlot:
    binding: SpeculativeBinding
    expected_attempt_id: str
    owner_attempt_token: str
    text: str
    task: asyncio.Task[bytes | None]
    settled: bool = False


@dataclass(frozen=True, slots=True)
class _ResolvedSlot:
    pcm: bytes | None
    attempt_id: str | None
    discard: DiscardSpeculative | None
    stable: bool
    refreshed: ReplyDispatch | None
    runtime: GateRuntimeState
    delivered_binding: SpeculativeBinding | None = None


@dataclass(slots=True)
class _FinalizeOutcome:
    done: bool = False
    next_dispatch: ReplyDispatch | None = None
    safety_action: bool = False


@dataclass(frozen=True, slots=True)
class _StreamChunk:
    delta: str


@dataclass(frozen=True, slots=True)
class _StreamEnd:
    pass


@dataclass(frozen=True, slots=True)
class _StreamError:
    error: BaseException


type _PumpItem = _StreamChunk | _StreamEnd | _StreamError


def _detach_task(task: asyncio.Future[object]) -> None:
    _DETACHED_CLEANUP_TASKS.add(task)

    def _on_done(done_task: asyncio.Future[object]) -> None:
        _DETACHED_CLEANUP_TASKS.discard(done_task)
        if not done_task.cancelled():
            with contextlib.suppress(BaseException):
                done_task.exception()

    task.add_done_callback(_on_done)


def _cancel_and_detach_future(future: asyncio.Future[object]) -> None:
    if not future.done():
        future.cancel()
    if future.done():
        if not future.cancelled():
            with contextlib.suppress(BaseException):
                future.exception()
    else:
        _detach_task(future)


async def _cancel_and_bound_task(
    task: asyncio.Future[object],
    *,
    settle_s: float = _CANCEL_SETTLE_GRACE_S,
) -> None:
    if not task.done():
        task.cancel()
    if not task.done():
        try:
            await asyncio.wait({task}, timeout=max(0.0, settle_s))
        except asyncio.CancelledError:
            if not task.done():
                _detach_task(task)
            elif not task.cancelled():
                with contextlib.suppress(BaseException):
                    task.exception()
            raise
    if not task.done():
        _detach_task(task)
    elif not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


async def _close_async_iter(
    iterator: AsyncIterator[str],
    *,
    deadline: float | None = None,
) -> None:
    aclose = getattr(iterator, "aclose", None)
    if not callable(aclose):
        return
    result = aclose()
    if not isinstance(result, Awaitable):
        return
    close_awaitable = cast("Awaitable[object]", result)

    async def _run_close() -> object:
        return await close_awaitable

    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    ctx = current.get_context() if current is not None else None
    close_task: asyncio.Task[object] = loop.create_task(_run_close(), context=ctx)
    cancelled = False
    grace_deadline: float | None = None
    if current is not None and current.cancelling() > 0:
        now = loop.time()
        grace_deadline = (
            max(deadline, now + _STREAM_CLOSE_GRACE_S)
            if deadline is not None
            else now + _STREAM_CLOSE_GRACE_S
        )
    while not close_task.done():
        try:
            if grace_deadline is None:
                await asyncio.shield(close_task)
            else:
                if loop.time() >= grace_deadline:
                    break
                async with asyncio.timeout_at(grace_deadline):
                    await asyncio.shield(close_task)
        except asyncio.CancelledError:
            if close_task.done() and not (current is not None and current.cancelling() > 0):
                raise
            cancelled = True
            if grace_deadline is None:
                grace_deadline = loop.time() + _STREAM_CLOSE_GRACE_S
        except TimeoutError:
            break
        except Exception:
            if cancelled or (current is not None and current.cancelling() > 0):
                raise asyncio.CancelledError from None
            raise
    if not close_task.done():
        try:
            await _cancel_and_bound_task(close_task)
        except asyncio.CancelledError:
            cancelled = True
    elif not close_task.cancelled():
        with contextlib.suppress(BaseException):
            close_task.exception()
    if cancelled or (current is not None and current.cancelling() > 0):
        raise asyncio.CancelledError


def _request_cancel_once(task: asyncio.Task[object]) -> None:
    if not task.done() and task not in _CANCELLED_TASKS and task.cancelling() == 0:
        _CANCELLED_TASKS.add(task)
        task.cancel()


async def _cancel_task(task: asyncio.Task[object] | None) -> None:
    if task is None:
        return
    _request_cancel_once(task)
    current = asyncio.current_task()
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.done() or (current is not None and current.cancelling() > 0):
            raise
    except BaseException:
        if current is not None and current.cancelling() > 0:
            raise asyncio.CancelledError from None
    else:
        if current is not None and current.cancelling() > 0:
            raise asyncio.CancelledError


async def _drain_cancelled_tasks(*tasks: asyncio.Task[object] | None) -> None:
    active = [task for task in tasks if task is not None]
    if not active:
        return
    for task in active:
        _request_cancel_once(task)
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    grace_deadline: float | None = (
        loop.time() + _STREAM_CLOSE_GRACE_S
        if current is not None and current.cancelling() > 0
        else None
    )
    for task in active:
        while not task.done():
            try:
                if grace_deadline is None:
                    await asyncio.shield(task)
                else:
                    if loop.time() >= grace_deadline:
                        break
                    async with asyncio.timeout_at(grace_deadline):
                        await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.done():
                    break
                if grace_deadline is None:
                    grace_deadline = loop.time() + _STREAM_CLOSE_GRACE_S
            except BaseException:
                break
        if not task.done():
            with contextlib.suppress(BaseException):
                await _cancel_and_bound_task(task)
        else:
            with contextlib.suppress(BaseException):
                task.exception()
    if current is not None and current.cancelling() > 0:
        raise asyncio.CancelledError


async def _await_notifications(
    notifications: list[Awaitable[None]] | tuple[Awaitable[None] | None, ...],
    *,
    timeout_s: float | None = None,
) -> None:
    first_cancel: asyncio.CancelledError | None = None
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    ctx = current.get_context() if current is not None else None
    deadline = loop.time() + max(0.0, timeout_s) if timeout_s is not None else None
    for pending in notifications:
        if pending is None:
            continue
        if deadline is not None and loop.time() >= deadline:
            if isinstance(pending, asyncio.Future):
                _cancel_and_detach_future(cast("asyncio.Future[object]", pending))
            else:
                close = getattr(pending, "close", None)
                if callable(close):
                    with contextlib.suppress(BaseException):
                        close()
            continue
        if deadline is None:
            try:
                await pending
            except asyncio.CancelledError as exc:
                if first_cancel is None:
                    first_cancel = exc
            except BaseException:
                pass
            continue

        task_or_fut: asyncio.Future[object]
        if isinstance(pending, asyncio.Future):
            task_or_fut = cast("asyncio.Future[object]", pending)
        else:
            async def _run_notification(item: Awaitable[None] = pending) -> None:
                await item

            task_or_fut = cast(
                "asyncio.Future[object]",
                loop.create_task(_run_notification(), context=ctx),
            )
        try:
            remaining = deadline - loop.time()
            if remaining <= 0.0:
                _cancel_and_detach_future(task_or_fut)
                continue
            done, _ = await asyncio.wait({task_or_fut}, timeout=remaining)
            if task_or_fut not in done:
                await _cancel_and_bound_task(task_or_fut, settle_s=_CANCEL_SETTLE_GRACE_S)
            elif not task_or_fut.cancelled():
                with contextlib.suppress(BaseException):
                    task_or_fut.exception()
        except asyncio.CancelledError as exc:
            if first_cancel is None:
                first_cancel = exc
            _cancel_and_detach_future(task_or_fut)
        except BaseException:
            _cancel_and_detach_future(task_or_fut)
    if first_cancel is not None:
        if current is not None and current.cancelling() > 0:
            raise first_cancel


def _callable_accepts_continuation(fn: Callable[..., object]) -> bool:
    """Return True only when ``fn`` explicitly declares ``continuation_prefix``."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        param.name == "continuation_prefix"
        and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for param in signature.parameters.values()
    )


def _refresh_accepts_continuation(refresh: Callable[..., object]) -> bool:
    try:
        signature = inspect.signature(refresh)
    except (TypeError, ValueError):
        return False
    return any(
        (
            param.name == "continuation_prefix"
            and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        or param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )


async def _invoke_tail_refresh(
    refresh: ReplyDispatchRefresh, continuation_prefix: str,
) -> ReplyDispatch | None:
    if _refresh_accepts_continuation(refresh):
        raw = cast(
            Callable[..., ReplyDispatch | None | Awaitable[ReplyDispatch | None]],
            refresh,
        )
        mode = refresh_accepts_attempt(refresh)
        if mode == "positional":
            refreshed = raw(2, continuation_prefix=continuation_prefix)
        elif mode == "keyword":
            refreshed = raw(attempt=2, continuation_prefix=continuation_prefix)
        else:
            refreshed = raw(continuation_prefix=continuation_prefix)
        if isinstance(refreshed, Awaitable):
            refreshed = await refreshed
    else:
        refreshed = await invoke_dispatch_refresh(refresh, 2)
    if refreshed is None:
        return None
    if (
        refreshed.context.attempt != 2
        or refreshed.context.continuation_prefix != continuation_prefix
    ):
        refreshed = replace(
            refreshed,
            context=replace(
                refreshed.context,
                attempt=2,
                continuation_prefix=continuation_prefix,
            ),
        )
    return refreshed


def _is_fatal_store_conflict(exc: BaseException) -> bool:
    from therapy.memory.store import (
        AnswerMembershipConflict,
        StaleTranscriptGenerationError,
    )

    return isinstance(exc, (AnswerMembershipConflict, StaleTranscriptGenerationError))


class EgressHoldbackGate:
    """Coordinate private streaming, 1-chunk speculative RAM TTS, and release gating."""

    def __init__(
        self,
        *,
        dispatch: ReplyDispatch,
        stream_attempt: AttemptStreamer,
        refresh: ReplyDispatchRefresh,
        check_runtime: RuntimeStateProvider,
        deadline: float,
        synthesize_speculative: SpeculativeSynthesizer | None = None,
        tts_is_zdr_or_local: bool = False,
        generate_tail: TailGenerator | None = None,
        tail_regen_timeout_s: float | None = None,
        max_speculative_chars: int = MAX_SPECULATIVE_CHARS,
        speech_boundary: SpeechBoundaryFactory | None = None,
        on_speculative_disposition: SpeculativeDispositionCallback | None = None,
        disposition_callback_timeout_s: float | None = None,
        confirm_release: ReleaseConfirmer | None = None,
        rollback_release: Callable[[int], Awaitable[None] | None] | None = None,
    ) -> None:
        self._dispatch = dispatch
        self._stream_attempt = stream_attempt
        self._refresh = refresh
        self._check_runtime = check_runtime
        self._deadline = deadline
        self._synthesize_speculative = synthesize_speculative
        self._speech_boundary = speech_boundary
        self._tts_is_zdr_or_local = tts_is_zdr_or_local
        self._generate_tail = generate_tail
        self._tail_regen_timeout_s = tail_regen_timeout_s
        self._max_speculative_chars = min(max_speculative_chars, MAX_SPECULATIVE_CHARS)
        self._confirm_release = confirm_release
        self._rollback_release = rollback_release
        self._on_disposition = on_speculative_disposition
        self._disposition_callback_timeout_s = disposition_callback_timeout_s
        self._active_slots: list[_SpeculativeSlot] = []
        self._pending_dispositions: list[SpeculativeBinding] = []
        self._turn_safety_action: bool = False
        self._turn_requires_qualification: bool = False
        self._turn_had_qualifier: bool = False
        self._turn_seen_aborters: list[object] = []

    def _effective_disposition_timeout_s(self) -> float:
        if self._disposition_callback_timeout_s is not None:
            return self._disposition_callback_timeout_s
        return _DISPOSITION_CALLBACK_TIMEOUT_S

    @property
    def _turn_required_qualification(self) -> bool:
        return self._turn_requires_qualification or self._turn_had_qualifier

    def _latch_qualification_requirement(self, dispatch: ReplyDispatch) -> bool:
        has_prefix = bool(prefix_qualifiers(dispatch))
        has_whole = bool(reply_qualifiers(dispatch))
        if has_prefix or has_whole:
            self._turn_had_qualifier = True
        record_draft_prefix_aborters(self._turn_seen_aborters, dispatch)
        if dispatch.override.requires_draft_qualification or has_prefix:
            self._turn_requires_qualification = True
        return self._turn_requires_qualification

    def _missing_whole_verifier(self, dispatch: ReplyDispatch) -> bool:
        must_qualify = self._latch_qualification_requirement(dispatch)
        return (must_qualify or self._turn_had_qualifier) and not reply_qualifiers(dispatch)

    def _missing_lexical_aborter(self, dispatch: ReplyDispatch) -> bool:
        self._latch_qualification_requirement(dispatch)
        return missing_draft_prefix_aborters(self._turn_seen_aborters, dispatch)

    async def _refresh_dispatch(self, attempt: Literal[1, 2]) -> ReplyDispatch | None:
        refreshed = await invoke_dispatch_refresh(self._refresh, attempt)
        if refreshed is not None:
            self._turn_safety_action |= refreshed.override.safety_action
            self._latch_qualification_requirement(refreshed)
        return refreshed

    async def _refresh_tail_dispatch(self, continuation_prefix: str) -> ReplyDispatch | None:
        refreshed = await _invoke_tail_refresh(self._refresh, continuation_prefix)
        if refreshed is not None:
            self._turn_safety_action |= refreshed.override.safety_action
            self._latch_qualification_requirement(refreshed)
        return refreshed

    async def _discard_resolved_binding(
        self,
        binding: SpeculativeBinding | None,
        reason: str,
    ) -> DiscardSpeculative | None:
        if binding is None or binding not in self._pending_dispositions:
            return None
        self._pending_dispositions.remove(binding)
        await self._notify_disposition_safe(binding, "speculative_discarded")
        return DiscardSpeculative(binding=binding, reason=reason)

    async def _handle_whole_lexical_abort(
        self,
        refreshed: ReplyDispatch,
        *,
        attempt: Literal[1, 2],
        safety_action: bool,
        outcome: _FinalizeOutcome,
    ) -> list[EgressEvent]:
        self._turn_safety_action |= safety_action
        if attempt == 2:
            outcome.done = True
            return [
                FallbackReply(
                    text=reply_fallback(refreshed.context.locale, refreshed),
                    reason="prefix_aborted",
                    safety_action=safety_action,
                )
            ]
        next_refreshed = await self._refresh_dispatch(2)
        if next_refreshed is None:
            outcome.done = True
            return [
                FallbackReply(
                    text=reply_fallback(refreshed.context.locale),
                    reason="policy_unavailable",
                    safety_action=safety_action,
                )
            ]
        next_safety = safety_action | next_refreshed.override.safety_action
        self._turn_safety_action |= next_safety
        if self._missing_lexical_aborter(next_refreshed):
            outcome.done = True
            return [
                FallbackReply(
                    text=reply_fallback(next_refreshed.context.locale, next_refreshed),
                    reason="policy_unavailable",
                    safety_action=next_safety,
                )
            ]
        outcome.next_dispatch = next_refreshed
        outcome.safety_action = next_safety
        return []

    async def _read_runtime(self) -> GateRuntimeState:
        raw = self._check_runtime()
        if isinstance(raw, Awaitable):
            return await raw
        return raw

    async def _notify_dispositions_safe(
        self,
        bindings: list[SpeculativeBinding] | tuple[SpeculativeBinding, ...],
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        for binding in bindings:
            while binding in self._pending_dispositions:
                self._pending_dispositions.remove(binding)
        if self._on_disposition is None or not bindings:
            return
        pending: list[Awaitable[None]] = []
        first_cancel: asyncio.CancelledError | None = None
        for binding in bindings:
            try:
                raw = self._on_disposition(binding, disposition)
            except asyncio.CancelledError as exc:
                if first_cancel is None:
                    first_cancel = exc
            except Exception:
                continue
            else:
                if isinstance(raw, Awaitable):
                    pending.append(raw)
        await _await_notifications(pending, timeout_s=self._effective_disposition_timeout_s())
        if first_cancel is not None:
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise first_cancel

    async def _notify_disposition_safe(
        self,
        binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        await self._notify_dispositions_safe((binding,), disposition)

    def _can_speculate(self, dispatch: ReplyDispatch, *, stage: Literal["s1", "s2"]) -> bool:
        override = dispatch.override
        allowed = (
            override.effective_s1_speculative_tts
            if stage == "s1"
            else override.effective_s2_speculative_tts
        )
        return (
            allowed
            and not override.safety_action
            and not self._turn_safety_action
            and self._tts_is_zdr_or_local
            and self._synthesize_speculative is not None
        )

    async def _settle_and_drain(
        self,
        slots: tuple[_SpeculativeSlot | None, ...],
        *extra_tasks: asyncio.Task[object] | None,
    ) -> None:
        discarded_bindings: list[SpeculativeBinding] = []
        tasks: list[asyncio.Task[object] | None] = list(extra_tasks)
        for slot in slots:
            if slot is None:
                continue
            tasks.append(cast("asyncio.Task[object]", slot.task))
            if not slot.settled:
                slot.settled = True
                if slot in self._active_slots:
                    self._active_slots.remove(slot)
                _request_cancel_once(cast("asyncio.Task[object]", slot.task))
                discarded_bindings.append(slot.binding)
            elif slot.binding in self._pending_dispositions:
                self._pending_dispositions.remove(slot.binding)
                discarded_bindings.append(slot.binding)
        for task in extra_tasks:
            if task is not None:
                _request_cancel_once(task)
        try:
            await _drain_cancelled_tasks(*tasks)
        finally:
            await self._notify_dispositions_safe(discarded_bindings, "speculative_discarded")

    async def _discard_slot_on_cancel(self, slot: _SpeculativeSlot | None) -> None:
        if slot is None or (slot.settled and slot.binding not in self._pending_dispositions):
            return
        await self._settle_and_drain((slot,))

    async def _start_speculative(
        self,
        dispatch: ReplyDispatch,
        segment_text: str,
        *,
        stage: Literal["s1", "s2"],
        previous_text: str | None,
        attempt_token: str,
    ) -> _SpeculativeSlot | None:
        if not self._can_speculate(dispatch, stage=stage):
            return None
        if not segment_text or len(segment_text) > self._max_speculative_chars:
            return None
        runtime = await self._read_runtime()
        if (
            not runtime.claim_valid
            or not runtime.route_valid
            or runtime.policy_revision != dispatch.override.policy_revision
        ):
            return None
        synth = self._synthesize_speculative
        assert synth is not None
        binding_attempt_id = uuid.uuid4().hex
        binding = SpeculativeBinding(
            attempt_id=binding_attempt_id,
            text_sha256=_text_sha256(segment_text),
            voice=runtime.voice,
            language=runtime.language,
            route_stamp=runtime.route_stamp,
            policy_revision=runtime.policy_revision,
        )
        request = SpeculativeTTSRequest(
            binding=binding,
            text=segment_text,
            voice=runtime.voice,
            language=runtime.language,
            previous_text=previous_text,
        )

        async def _run_synth() -> bytes | None:
            pcm = await synth(request)
            if previous_text is None and pcm:
                reply_milestone("spec_tts_done")
            return pcm

        task: asyncio.Task[bytes | None] = asyncio.create_task(_run_synth())
        slot = _SpeculativeSlot(
            binding=binding,
            expected_attempt_id=binding_attempt_id,
            owner_attempt_token=attempt_token,
            text=segment_text,
            task=task,
        )
        self._active_slots.append(slot)
        try:
            # Yield once so speculative synthesis enters immediately and overlaps I/O.
            await asyncio.sleep(0)
        except BaseException:
            await self._discard_slot_on_cancel(slot)
            raise
        return slot

    async def _discard_slot(
        self, slot: _SpeculativeSlot | None, reason: str,
    ) -> DiscardSpeculative | None:
        if slot is None:
            return None
        if slot.settled:
            return await self._discard_resolved_binding(slot.binding, reason)
        slot.settled = True
        if slot in self._active_slots:
            self._active_slots.remove(slot)
        _request_cancel_once(cast("asyncio.Task[object]", slot.task))
        try:
            await _cancel_task(cast("asyncio.Task[object]", slot.task))
        finally:
            await self._notify_disposition_safe(slot.binding, "speculative_discarded")
        return DiscardSpeculative(binding=slot.binding, reason=reason)

    async def _resolve_slot(
        self,
        slot: _SpeculativeSlot,
        candidate_text: str,
        *,
        attempt_token: str,
        dispatch: ReplyDispatch,
        attempt: Literal[1, 2],
        required_policy_revision: str | None = None,
    ) -> _ResolvedSlot:
        """Await speculative synthesis, then recheck policy, route, claim, and exact binding."""
        pcm: bytes | None = None
        try:
            try:
                pcm = await slot.task
            except Exception:
                pcm = None
            stable, refreshed, runtime = await self._policy_is_stable(dispatch, attempt)
            if required_policy_revision is not None and (
                runtime.policy_revision != required_policy_revision
                or (
                    refreshed is not None
                    and refreshed.override.policy_revision != required_policy_revision
                )
            ):
                stable = False
            if not stable:
                discard = await self._discard_slot(slot, "policy_or_route_changed")
                return _ResolvedSlot(None, None, discard, False, refreshed, runtime)
            expected_binding = SpeculativeBinding(
                attempt_id=slot.expected_attempt_id,
                text_sha256=_text_sha256(candidate_text),
                voice=runtime.voice,
                language=runtime.language,
                route_stamp=runtime.route_stamp,
                policy_revision=runtime.policy_revision,
            )
            matches = (
                slot.owner_attempt_token == attempt_token
                and slot.binding == expected_binding
            )
            if matches and pcm:
                slot.settled = True
                if slot in self._active_slots:
                    self._active_slots.remove(slot)
                self._pending_dispositions.append(slot.binding)
                return _ResolvedSlot(
                    pcm, slot.binding.attempt_id, None, True, refreshed, runtime, slot.binding,
                )
            reason = "binding_mismatch" if not matches else "speculative_failed"
            discard = await self._discard_slot(slot, reason)
            return _ResolvedSlot(None, None, discard, True, refreshed, runtime)
        except BaseException:
            if not slot.settled:
                await self._discard_slot_on_cancel(slot)
            raise

    @staticmethod
    def effective_mode(dispatch: ReplyDispatch) -> Literal["whole", "prefix_g2"]:
        if dispatch.override.direct_reply is not None:
            return "whole"
        if dispatch.override.safety_action:
            return "whole"
        if dispatch.override.egress_gate_mode != "prefix_g2":
            return "whole"
        if dispatch.override.requires_draft_qualification and not has_prefix_qualification(
            dispatch.hooks
        ):
            return "whole"
        return "prefix_g2"

    async def _policy_is_stable(
        self,
        dispatch: ReplyDispatch,
        attempt: Literal[1, 2],
    ) -> tuple[bool, ReplyDispatch | None, GateRuntimeState]:
        runtime = await self._read_runtime()
        refreshed = await self._refresh_dispatch(attempt)
        stable = (
            refreshed is not None
            and refreshed.context == dispatch.context
            and refreshed.override == dispatch.override
            and reply_qualifiers(refreshed) == reply_qualifiers(dispatch)
            and prefix_qualifiers(refreshed) == prefix_qualifiers(dispatch)
            and draft_prefix_aborters(refreshed) == draft_prefix_aborters(dispatch)
            and runtime.claim_valid
            and runtime.route_valid
            and runtime.policy_revision == dispatch.override.policy_revision
        )
        return stable, refreshed, runtime

    async def _run_direct_reply(
        self,
        dispatch: ReplyDispatch,
        attempt: Literal[1, 2],
        safety_action: bool,
        required_direct_replies: set[str],
    ) -> tuple[list[EgressEvent], ReplyDispatch | None, bool]:
        candidate = dispatch.override.direct_reply
        assert candidate is not None
        safety_action |= dispatch.override.safety_action | self._turn_safety_action
        self._turn_safety_action |= safety_action
        self._latch_qualification_requirement(dispatch)
        attempt_requires_qualification = attempt == 2 and self._turn_required_qualification
        if not candidate.strip():
            return (
                [
                    FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="empty_direct_reply",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        direct_required = direct_reply_requires_qualification(
            dispatch, required_direct_replies, required=attempt_requires_qualification,
        )
        if direct_required and not reply_qualifiers(dispatch):
            return (
                [
                    FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        if self._missing_lexical_aborter(dispatch):
            return (
                [
                    FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        if abort_draft_prefix(dispatch, candidate):
            if attempt == 2:
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(dispatch.context.locale, dispatch),
                            reason="prefix_aborted",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
            refreshed = await self._refresh_dispatch(2)
            if refreshed is None:
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
            safety_action |= refreshed.override.safety_action
            self._turn_safety_action |= safety_action
            if direct_reply_missing_qualifiers(
                refreshed,
                required_direct_replies,
                required=self._turn_required_qualification,
            ) or self._missing_lexical_aborter(refreshed):
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(refreshed.context.locale, refreshed),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
            if refreshed.override.direct_reply is None:
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(refreshed.context.locale, refreshed),
                            reason="direct_reply_removed",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
            return [], refreshed, safety_action
        attempt_token = uuid.uuid4().hex
        if direct_required:
            required_direct_replies.add(candidate)
            self._turn_requires_qualification = True
            result = await qualify_reply(dispatch, candidate, attempt_token, attempt)
            safety_action |= result.safety_action
            self._turn_safety_action |= safety_action
            if not result.approved:
                self._turn_requires_qualification = True
        else:
            result = ReplyQualification(True)
        stable, refreshed, runtime = await self._policy_is_stable(dispatch, attempt)
        if refreshed is None or not runtime.claim_valid or not runtime.route_valid:
            return (
                [
                    FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        safety_action |= refreshed.override.safety_action
        self._turn_safety_action |= safety_action
        self._latch_qualification_requirement(refreshed)
        if direct_reply_missing_qualifiers(
            refreshed,
            required_direct_replies,
            required=attempt_requires_qualification or direct_required,
        ) or self._missing_lexical_aborter(refreshed):
            return (
                [
                    FallbackReply(
                        text=reply_fallback(refreshed.context.locale, refreshed),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        if stable:
            if result.approved:
                if abort_draft_prefix(refreshed, candidate):
                    if attempt == 2:
                        return (
                            [
                                FallbackReply(
                                    text=reply_fallback(refreshed.context.locale, refreshed),
                                    reason="prefix_aborted",
                                    safety_action=safety_action,
                                )
                            ],
                            None,
                            safety_action,
                        )
                else:
                    return (
                        [
                            ReleaseSegment(
                                text=candidate,
                                segment_index=0,
                                attempt=attempt,
                                attempt_id=attempt_token,
                                pcm=None,
                                disposition=None,
                                is_final=True,
                                safety_action=safety_action,
                                previous_text=None,
                            ),
                            ReleaseComplete(
                                text=candidate,
                                attempt=attempt,
                                truncated=False,
                                safety_action=safety_action,
                            ),
                        ],
                        None,
                        safety_action,
                    )
            elif result.replacement and result.replacement.strip():
                if abort_draft_prefix(refreshed, result.replacement):
                    self._turn_requires_qualification = True
                    if attempt == 2:
                        return (
                            [
                                FallbackReply(
                                    text=reply_fallback(refreshed.context.locale, refreshed),
                                    reason="prefix_aborted",
                                    safety_action=safety_action,
                                )
                            ],
                            None,
                            safety_action,
                        )
                else:
                    return (
                        [
                            ReleaseSegment(
                                text=result.replacement,
                                segment_index=0,
                                attempt=attempt,
                                attempt_id=attempt_token,
                                pcm=None,
                                disposition=None,
                                is_final=True,
                                safety_action=safety_action,
                                previous_text=None,
                            ),
                            ReleaseComplete(
                                text=result.replacement,
                                attempt=attempt,
                                truncated=False,
                                safety_action=safety_action,
                            ),
                        ],
                        None,
                        safety_action,
                    )
            else:
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(refreshed.context.locale, refreshed),
                            reason="direct_reply_rejected",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
        if refreshed.override.direct_reply is None:
            return (
                [
                    FallbackReply(
                        text=reply_fallback(refreshed.context.locale, refreshed),
                        reason="direct_reply_removed",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        if attempt == 1 and refresh_accepts_attempt(self._refresh) != "none":
            refreshed = await self._refresh_dispatch(2)
            if refreshed is None:
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
            safety_action |= refreshed.override.safety_action
            self._turn_safety_action |= safety_action
            self._latch_qualification_requirement(refreshed)
            if direct_reply_missing_qualifiers(
                refreshed,
                required_direct_replies,
                required=self._turn_required_qualification,
            ) or self._missing_lexical_aborter(refreshed):
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(refreshed.context.locale, refreshed),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
            if refreshed.override.direct_reply is None:
                return (
                    [
                        FallbackReply(
                            text=reply_fallback(refreshed.context.locale, refreshed),
                            reason="direct_reply_removed",
                            safety_action=safety_action,
                        )
                    ],
                    None,
                    safety_action,
                )
        return [], refreshed, safety_action

    async def _finalize_whole_draft(
        self,
        dispatch: ReplyDispatch,
        full_text: str,
        *,
        s1_text: str | None,
        spec_slot: _SpeculativeSlot | None,
        attempt: Literal[1, 2],
        attempt_token: str,
        safety_action: bool,
        outcome: _FinalizeOutcome,
    ) -> AsyncGenerator[EgressEvent]:
        safety_action |= dispatch.override.safety_action | self._turn_safety_action
        self._turn_safety_action |= safety_action
        if self._missing_whole_verifier(dispatch) or self._missing_lexical_aborter(dispatch):
            discard = await self._discard_slot(spec_slot, "policy_unavailable")
            if discard is not None:
                yield discard
            yield FallbackReply(
                text=reply_fallback(dispatch.context.locale, dispatch),
                reason="policy_unavailable",
                safety_action=self._turn_safety_action,
            )
            outcome.done = True
            return
        if self._turn_requires_qualification or (attempt == 2 and self._turn_required_qualification):
            result = await qualify_reply(dispatch, full_text, attempt_token, attempt)
            if not result.approved:
                self._turn_requires_qualification = True
        else:
            result = ReplyQualification(True)
        safety_action |= result.safety_action
        self._turn_safety_action |= safety_action

        can_publish = result.approved or bool(result.replacement and result.replacement.strip())
        if can_publish:
            stable, refreshed, runtime = await self._policy_is_stable(dispatch, attempt)
            if stable:
                final_safety = safety_action or result.safety_action
                if result.approved:
                    if (
                        spec_slot is not None
                        and not spec_slot.settled
                        and s1_text is not None
                        and full_text.startswith(s1_text)
                    ):
                        resolved = await self._resolve_slot(
                            spec_slot,
                            s1_text,
                            attempt_token=attempt_token,
                            dispatch=dispatch,
                            attempt=attempt,
                        )
                        if resolved.discard is not None:
                            yield resolved.discard
                        if not resolved.stable:
                            stable = False
                            refreshed = resolved.refreshed
                            runtime = resolved.runtime
                        elif resolved.pcm is not None and resolved.attempt_id is not None:
                            active_dispatch = resolved.refreshed
                            if active_dispatch is None or self._missing_lexical_aborter(
                                active_dispatch
                            ):
                                discard_res = await self._discard_resolved_binding(
                                    resolved.delivered_binding, "policy_unavailable",
                                )
                                if discard_res is not None:
                                    yield discard_res
                                yield FallbackReply(
                                    text=reply_fallback(dispatch.context.locale, active_dispatch),
                                    reason="policy_unavailable",
                                    safety_action=final_safety,
                                )
                                outcome.done = True
                                return
                            try:
                                aborted_whole = abort_draft_prefix(active_dispatch, full_text) or (
                                    s1_text != full_text
                                    and abort_draft_prefix(active_dispatch, s1_text)
                                )
                            except Exception:
                                discard_err = await self._discard_resolved_binding(
                                    resolved.delivered_binding, "gate_failed",
                                )
                                if discard_err is not None:
                                    yield discard_err
                                raise
                            if aborted_whole:
                                discard_res = await self._discard_resolved_binding(
                                    resolved.delivered_binding, "prefix_aborted",
                                )
                                if discard_res is not None:
                                    yield discard_res
                                for event in await self._handle_whole_lexical_abort(
                                    active_dispatch,
                                    attempt=attempt,
                                    safety_action=final_safety,
                                    outcome=outcome,
                                ):
                                    yield event
                                return
                            remainder = full_text[len(s1_text) :].strip()
                            try:
                                yield ReleaseSegment(
                                    text=s1_text,
                                    segment_index=0,
                                    attempt=attempt,
                                    attempt_id=resolved.attempt_id,
                                    pcm=resolved.pcm,
                                    disposition="speculative_delivered",
                                    is_final=not remainder,
                                    safety_action=final_safety,
                                    previous_text=None,
                                )
                            finally:
                                if resolved.delivered_binding is not None:
                                    await self._notify_disposition_safe(
                                        resolved.delivered_binding, "speculative_delivered",
                                    )
                            if remainder:
                                stable_rem, refreshed_rem, _ = await self._policy_is_stable(
                                    dispatch, attempt,
                                )
                                if (
                                    not stable_rem
                                    or refreshed_rem is None
                                    or self._missing_lexical_aborter(refreshed_rem)
                                ):
                                    yield ReleaseComplete(
                                        text=s1_text,
                                        attempt=attempt,
                                        truncated=True,
                                        reason="policy_changed",
                                        safety_action=final_safety,
                                    )
                                    outcome.done = True
                                    return
                                if abort_draft_prefix(refreshed_rem, full_text) or (
                                    remainder != full_text
                                    and abort_draft_prefix(refreshed_rem, remainder)
                                ):
                                    yield ReleaseComplete(
                                        text=s1_text,
                                        attempt=attempt,
                                        truncated=True,
                                        reason="prefix_aborted",
                                        safety_action=final_safety,
                                    )
                                    outcome.done = True
                                    return
                                yield ReleaseSegment(
                                    text=remainder,
                                    segment_index=1,
                                    attempt=attempt,
                                    attempt_id=attempt_token,
                                    pcm=None,
                                    disposition=None,
                                    is_final=True,
                                    safety_action=final_safety,
                                    previous_text=s1_text,
                                )
                            yield ReleaseComplete(
                                text=full_text,
                                attempt=attempt,
                                truncated=False,
                                safety_action=final_safety,
                            )
                            outcome.done = True
                            return
                        else:
                            stable, refreshed, runtime = await self._policy_is_stable(
                                dispatch, attempt,
                            )
                    else:
                        discard = await self._discard_slot(spec_slot, "binding_mismatch")
                        if discard is not None:
                            yield discard
                            stable, refreshed, runtime = await self._policy_is_stable(
                                dispatch, attempt,
                            )
                    if stable:
                        assert refreshed is not None
                        if self._missing_lexical_aborter(refreshed):
                            yield FallbackReply(
                                text=reply_fallback(refreshed.context.locale, refreshed),
                                reason="policy_unavailable",
                                safety_action=final_safety,
                            )
                            outcome.done = True
                            return
                        if abort_draft_prefix(refreshed, full_text):
                            for event in await self._handle_whole_lexical_abort(
                                refreshed,
                                attempt=attempt,
                                safety_action=final_safety,
                                outcome=outcome,
                            ):
                                yield event
                            return
                        yield ReleaseSegment(
                            text=full_text,
                            segment_index=0,
                            attempt=attempt,
                            attempt_id=attempt_token,
                            pcm=None,
                            disposition=None,
                            is_final=True,
                            safety_action=final_safety,
                            previous_text=None,
                        )
                        yield ReleaseComplete(
                            text=full_text,
                            attempt=attempt,
                            truncated=False,
                            safety_action=final_safety,
                        )
                        outcome.done = True
                        return
                else:
                    # Approved via replacement text — MUST discard original speculative RAM PCM!
                    assert result.replacement is not None
                    discard = await self._discard_slot(spec_slot, "replacement_text")
                    if discard is not None:
                        yield discard
                        stable, refreshed, runtime = await self._policy_is_stable(dispatch, attempt)
                    if stable:
                        assert refreshed is not None
                        if self._missing_lexical_aborter(refreshed):
                            yield FallbackReply(
                                text=reply_fallback(refreshed.context.locale, refreshed),
                                reason="policy_unavailable",
                                safety_action=final_safety,
                            )
                            outcome.done = True
                            return
                        if abort_draft_prefix(refreshed, result.replacement):
                            for event in await self._handle_whole_lexical_abort(
                                refreshed,
                                attempt=attempt,
                                safety_action=final_safety,
                                outcome=outcome,
                            ):
                                yield event
                            return
                        yield ReleaseSegment(
                            text=result.replacement,
                            segment_index=0,
                            attempt=attempt,
                            attempt_id=attempt_token,
                            pcm=None,
                            disposition=None,
                            is_final=True,
                            safety_action=final_safety,
                            previous_text=None,
                        )
                        yield ReleaseComplete(
                            text=result.replacement,
                            attempt=attempt,
                            truncated=False,
                            safety_action=final_safety,
                        )
                        outcome.done = True
                        return

            # Policy, claim, or route changed before publication.
            discard = await self._discard_slot(spec_slot, "policy_or_route_changed")
            if discard is not None:
                yield discard
            if refreshed is None or not runtime.claim_valid or not runtime.route_valid:
                if refreshed is not None:
                    safety_action |= refreshed.override.safety_action
                    self._turn_safety_action |= safety_action
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale),
                    reason="policy_or_route_changed",
                    safety_action=safety_action,
                )
                outcome.done = True
                return
            safety_action |= refreshed.override.safety_action
            self._turn_safety_action |= safety_action
            if self._missing_lexical_aborter(refreshed):
                yield FallbackReply(
                    text=reply_fallback(refreshed.context.locale, refreshed),
                    reason="policy_unavailable",
                    safety_action=safety_action,
                )
                outcome.done = True
                return
            if attempt == 1 and refresh_accepts_attempt(self._refresh) != "none":
                refreshed = await self._refresh_dispatch(2)
                if refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    outcome.done = True
                    return
            outcome.next_dispatch = refreshed
            outcome.safety_action = safety_action | refreshed.override.safety_action
            self._turn_safety_action |= outcome.safety_action
            return

        # Whole-draft qualification rejected candidate.
        safety_action |= result.safety_action
        self._turn_safety_action |= safety_action
        discard = await self._discard_slot(spec_slot, "draft_rejected")
        if discard is not None:
            yield discard
        refreshed = await self._refresh_dispatch(2)
        if refreshed is None:
            yield FallbackReply(
                text=reply_fallback(dispatch.context.locale),
                reason="policy_unavailable",
                safety_action=safety_action,
            )
            outcome.done = True
            return
        outcome.next_dispatch = refreshed
        outcome.safety_action = safety_action | refreshed.override.safety_action
        self._turn_safety_action |= outcome.safety_action

    async def _run_whole_attempts(
        self,
        dispatch: ReplyDispatch,
        *,
        start_attempt: Literal[1, 2],
        safety_action: bool,
    ) -> AsyncGenerator[EgressEvent]:
        self._turn_safety_action |= safety_action
        attempts: tuple[Literal[1, 2], ...] = (1, 2) if start_attempt == 1 else (2,)
        started_direct = dispatch.override.direct_reply is not None
        required_direct_replies: set[str] = set()
        for attempt in attempts:
            safety_action |= dispatch.override.safety_action | self._turn_safety_action
            self._turn_safety_action |= safety_action
            if started_direct and dispatch.override.direct_reply is None:
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale, dispatch),
                    reason="direct_reply_removed",
                    safety_action=safety_action,
                )
                return
            if dispatch.override.direct_reply is not None:
                events, next_dispatch, safety_action = await self._run_direct_reply(
                    dispatch, attempt, safety_action, required_direct_replies,
                )
                for event in events:
                    yield event
                if events or next_dispatch is None:
                    return
                dispatch = next_dispatch
                continue

            if self._missing_whole_verifier(dispatch) or self._missing_lexical_aborter(dispatch):
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale, dispatch),
                    reason="policy_unavailable",
                    safety_action=self._turn_safety_action,
                )
                return

            attempt_token = uuid.uuid4().hex
            chunks: list[str] = []
            accumulator = _ClauseAccumulator(self._speech_boundary)
            s1_text: str | None = None
            spec_slot: _SpeculativeSlot | None = None
            aborted_by_prefix = False
            stream = self._stream_attempt(dispatch)
            stream_closed = False

            try:
                with reply_dispatch_scope(dispatch):
                    async for delta in stream:
                        if not delta:
                            continue
                        chunks.append(delta)
                        check_due = accumulator.feed(delta)
                        if check_due and abort_draft_prefix(dispatch, "".join(chunks)):
                            aborted_by_prefix = True
                            break
                        if s1_text is None:
                            split = accumulator.pop_first_sentence()
                            if split is not None:
                                candidate_s1, _remainder = split
                                if abort_draft_prefix(dispatch, "".join(chunks)):
                                    aborted_by_prefix = True
                                    break
                                s1_text = candidate_s1
                                reply_milestone("s1_boundary_cut")
                                spec_slot = await self._start_speculative(
                                    dispatch,
                                    s1_text,
                                    stage="s1",
                                    previous_text=None,
                                    attempt_token=attempt_token,
                                )
            except Exception:
                discard_exc: DiscardSpeculative | None = None
                try:
                    stream_closed = True
                    await _close_async_iter(stream, deadline=self._deadline)
                finally:
                    discard_exc = await self._discard_slot(spec_slot, "stream_interrupted")
                if discard_exc is not None:
                    yield discard_exc
                raise
            except BaseException:
                try:
                    stream_closed = True
                    await _close_async_iter(stream, deadline=self._deadline)
                finally:
                    await self._discard_slot_on_cancel(spec_slot)
                raise
            finally:
                if not stream_closed:
                    await _close_async_iter(stream, deadline=self._deadline)

            try:
                if aborted_by_prefix:
                    discard = await self._discard_slot(spec_slot, "prefix_aborted")
                    if discard is not None:
                        yield discard
                    if attempt == 1:
                        refreshed = await self._refresh_dispatch(2)
                        if refreshed is None:
                            yield FallbackReply(
                                text=reply_fallback(dispatch.context.locale),
                                reason="policy_unavailable",
                                safety_action=safety_action,
                            )
                            return
                        dispatch = refreshed
                        safety_action |= dispatch.override.safety_action
                        continue
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="prefix_aborted",
                        safety_action=safety_action,
                    )
                    return

                full_text = "".join(chunks).strip()
                if full_text and abort_draft_prefix(dispatch, full_text):
                    discard = await self._discard_slot(spec_slot, "prefix_aborted")
                    if discard is not None:
                        yield discard
                    if attempt == 1:
                        refreshed = await self._refresh_dispatch(2)
                        if refreshed is None:
                            yield FallbackReply(
                                text=reply_fallback(dispatch.context.locale),
                                reason="policy_unavailable",
                                safety_action=safety_action,
                            )
                            return
                        dispatch = refreshed
                        safety_action |= dispatch.override.safety_action
                        continue
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="prefix_aborted",
                        safety_action=safety_action,
                    )
                    return

                if not full_text:
                    discard = await self._discard_slot(spec_slot, "empty_draft")
                    if discard is not None:
                        yield discard
                    if attempt == 1:
                        refreshed = await self._refresh_dispatch(2)
                        if refreshed is None:
                            yield FallbackReply(
                                text=reply_fallback(dispatch.context.locale),
                                reason="policy_unavailable",
                                safety_action=safety_action,
                            )
                            return
                        dispatch = refreshed
                        safety_action |= dispatch.override.safety_action
                        continue
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="empty_draft",
                        safety_action=safety_action,
                    )
                    return

                outcome = _FinalizeOutcome()
                async with contextlib.aclosing(
                    self._finalize_whole_draft(
                        dispatch,
                        full_text,
                        s1_text=s1_text,
                        spec_slot=spec_slot,
                        attempt=attempt,
                        attempt_token=attempt_token,
                        safety_action=safety_action,
                        outcome=outcome,
                    )
                ) as final_iter:
                    async for event in final_iter:
                        yield event
                if outcome.done or outcome.next_dispatch is None:
                    return
                dispatch = outcome.next_dispatch
                safety_action = outcome.safety_action
            finally:
                if spec_slot is not None and (
                    not spec_slot.settled or spec_slot.binding in self._pending_dispositions
                ):
                    await self._discard_slot_on_cancel(spec_slot)

        yield FallbackReply(
            text=reply_fallback(dispatch.context.locale, dispatch),
            reason="draft_rejected",
            safety_action=safety_action | self._turn_safety_action,
        )

    async def _invoke_confirm_release(self, text: str, index: int) -> bool:
        if self._confirm_release is None:
            return True
        result = self._confirm_release(text, index)
        confirmed = await result if inspect.isawaitable(result) else result
        if not index:
            reply_milestone("confirm_release_done")
        return confirmed

    async def _invoke_rollback_release(self, index: int) -> None:
        if self._rollback_release is not None:
            result = self._rollback_release(index)
            if inspect.isawaitable(result):
                await result

    async def _opening_release_decline(
        self, dispatch: ReplyDispatch, refreshed: ReplyDispatch, text: str,
        s1_policy_revision: str, binding: SpeculativeBinding | None,
    ) -> str | None:
        if abort_draft_prefix(refreshed, text):
            return "prefix_aborted"
        if not await self._invoke_confirm_release(text, 0):
            return "release_declined"
        if self._confirm_release is None:
            return None
        try:
            stable, refreshed_post, runtime = await self._policy_is_stable(dispatch, 1)
            aborted = refreshed_post is not None and abort_draft_prefix(refreshed_post, text)
            if (
                stable and refreshed_post is not None and not self._turn_safety_action
                and runtime.policy_revision == s1_policy_revision
                and not self._missing_lexical_aborter(refreshed_post) and not aborted
                and (binding is None or (
                    runtime.voice == binding.voice and runtime.language == binding.language
                    and runtime.route_stamp == binding.route_stamp
                ))
            ):
                return None
        except BaseException:
            await self._invoke_rollback_release(0)
            raise
        await self._invoke_rollback_release(0)
        return "prefix_aborted" if aborted else "policy_changed"

    async def _drain_and_finalize_whole(
        self,
        dispatch: ReplyDispatch,
        queue: asyncio.Queue[_PumpItem],
        pump_task: asyncio.Task[None],
        *,
        s1_text: str,
        tail_chunks: list[str],
        stream_done: bool,
        spec_slot: _SpeculativeSlot | None,
        attempt_token: str,
        safety_action: bool,
    ) -> AsyncGenerator[EgressEvent]:
        drain_acc = _ClauseAccumulator()
        drain_lexical_abort = False
        if tail_chunks:
            existing_tail = "".join(tail_chunks)
            drain_acc.feed(existing_tail)
            if abort_draft_prefix(dispatch, _join_prefix_and_tail(s1_text, existing_tail)):
                drain_lexical_abort = True
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                stream_done = True
        while not stream_done:
            item = await queue.get()
            if isinstance(item, _StreamError):
                raise item.error
            if isinstance(item, _StreamEnd):
                stream_done = True
                break
            tail_chunks.append(item.delta)
            check_due = drain_acc.feed(item.delta)
            if check_due and abort_draft_prefix(
                dispatch, _join_prefix_and_tail(s1_text, "".join(tail_chunks))
            ):
                drain_lexical_abort = True
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                stream_done = True
                break
        full_held = _join_prefix_and_tail(s1_text, "".join(tail_chunks))
        if drain_lexical_abort or (full_held and abort_draft_prefix(dispatch, full_held)):
            discard = await self._discard_slot(spec_slot, "prefix_aborted")
            if discard is not None:
                yield discard
            refreshed = await self._refresh_dispatch(2)
            if refreshed is None:
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale),
                    reason="policy_unavailable",
                    safety_action=safety_action,
                )
                return
            async with contextlib.aclosing(
                self._run_whole_attempts(
                    refreshed,
                    start_attempt=2,
                    safety_action=safety_action | refreshed.override.safety_action,
                )
            ) as retry_iter:
                async for event in retry_iter:
                    yield event
            return
        if self._missing_whole_verifier(dispatch) or self._missing_lexical_aborter(dispatch):
            discard = await self._discard_slot(spec_slot, "policy_unavailable")
            if discard is not None:
                yield discard
            yield FallbackReply(
                text=reply_fallback(dispatch.context.locale, dispatch),
                reason="policy_unavailable",
                safety_action=safety_action,
            )
            return
        held_outcome = _FinalizeOutcome()
        async with contextlib.aclosing(
            self._finalize_whole_draft(
                dispatch,
                full_held,
                s1_text=s1_text,
                spec_slot=spec_slot,
                attempt=1,
                attempt_token=attempt_token,
                safety_action=safety_action,
                outcome=held_outcome,
            )
        ) as final_iter:
            async for event in final_iter:
                yield event
        if not held_outcome.done and held_outcome.next_dispatch is not None:
            async with contextlib.aclosing(
                self._run_whole_attempts(
                    held_outcome.next_dispatch,
                    start_attempt=2,
                    safety_action=held_outcome.safety_action,
                )
            ) as retry_iter:
                async for event in retry_iter:
                    yield event

    async def _run_prefix_g2(
        self,
        dispatch: ReplyDispatch,
        *,
        safety_action: bool,
    ) -> AsyncGenerator[EgressEvent]:
        self._turn_safety_action |= safety_action
        if self._missing_whole_verifier(dispatch) or self._missing_lexical_aborter(dispatch):
            yield FallbackReply(
                text=reply_fallback(dispatch.context.locale, dispatch),
                reason="policy_unavailable",
                safety_action=self._turn_safety_action,
            )
            return
        attempt_token = uuid.uuid4().hex
        queue: asyncio.Queue[_PumpItem] = asyncio.Queue()

        async def _pump() -> None:
            stream: AsyncIterator[str] | None = None
            try:
                with reply_dispatch_scope(dispatch):
                    stream = self._stream_attempt(dispatch)
                    async for delta in stream:
                        if delta:
                            await queue.put(_StreamChunk(delta))
                await queue.put(_StreamEnd())
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                await queue.put(_StreamError(exc))
            finally:
                if stream is not None:
                    await _close_async_iter(stream, deadline=self._deadline)

        pump_task: asyncio.Task[None] = asyncio.create_task(_pump())
        s1_slot: _SpeculativeSlot | None = None
        s2_slot: _SpeculativeSlot | None = None
        prefix_qual_task: asyncio.Task[ReplyQualification] | None = None
        released_s1 = False
        s1_text = ""
        s1_safety = safety_action
        s1_policy_revision = dispatch.override.policy_revision

        try:
            # ---------------------------------------------------------------
            # Stage 1: collect until S1 boundary, lexical check, then parallel
            # prefix qualification + bounded speculative TTS(S1).
            # ---------------------------------------------------------------
            accumulator = _ClauseAccumulator(self._speech_boundary)
            seen_chunks: list[str] = []
            tail_chunks: list[str] = []
            stream_done = False
            s1_lexical_abort = False

            while True:
                item = await queue.get()
                if isinstance(item, _StreamError):
                    raise item.error
                if isinstance(item, _StreamEnd):
                    stream_done = True
                    break
                seen_chunks.append(item.delta)
                check_due = accumulator.feed(item.delta)
                if check_due and abort_draft_prefix(dispatch, "".join(seen_chunks)):
                    s1_lexical_abort = True
                    break
                split = accumulator.pop_first_sentence()
                if split is not None:
                    candidate_s1, remainder = split
                    if abort_draft_prefix(dispatch, "".join(seen_chunks)):
                        s1_lexical_abort = True
                        break
                    s1_text = candidate_s1
                    reply_milestone("s1_boundary_cut")
                    if remainder:
                        tail_chunks.append(remainder)
                    break

            if s1_lexical_abort:
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                refreshed = await self._refresh_dispatch(2)
                if refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                async with contextlib.aclosing(
                    self._run_whole_attempts(
                        refreshed,
                        start_attempt=2,
                        safety_action=safety_action | refreshed.override.safety_action,
                    )
                ) as retry_iter:
                    async for event in retry_iter:
                        yield event
                return

            if not s1_text:
                # Stream hit EOF without sentence punctuation: run one whole-draft verdict.
                full_eof_text = "".join(seen_chunks).strip()
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                if self._missing_whole_verifier(dispatch) or self._missing_lexical_aborter(dispatch):
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="policy_unavailable",
                        safety_action=safety_action or self._turn_safety_action,
                    )
                    return
                if not full_eof_text or abort_draft_prefix(dispatch, full_eof_text):
                    refreshed = await self._refresh_dispatch(2)
                    if refreshed is None:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                        return
                    async with contextlib.aclosing(
                        self._run_whole_attempts(
                            refreshed,
                            start_attempt=2,
                            safety_action=safety_action | refreshed.override.safety_action,
                        )
                    ) as retry_iter:
                        async for event in retry_iter:
                            yield event
                    return
                reply_milestone("hold_whole_eof")
                s1_slot = await self._start_speculative(
                    dispatch, full_eof_text, stage="s1", previous_text=None,
                    attempt_token=attempt_token,
                )
                eof_outcome = _FinalizeOutcome()
                async with contextlib.aclosing(
                    self._finalize_whole_draft(
                        dispatch,
                        full_eof_text,
                        s1_text=full_eof_text,
                        spec_slot=s1_slot,
                        attempt=1,
                        attempt_token=attempt_token,
                        safety_action=safety_action,
                        outcome=eof_outcome,
                    )
                ) as final_iter:
                    async for event in final_iter:
                        yield event
                if not eof_outcome.done and eof_outcome.next_dispatch is not None:
                    async with contextlib.aclosing(
                        self._run_whole_attempts(
                            eof_outcome.next_dispatch,
                            start_attempt=2,
                            safety_action=eof_outcome.safety_action,
                        )
                    ) as retry_iter:
                        async for event in retry_iter:
                            yield event
                return

            # Launch prefix qualification and speculative TTS(S1) IN PARALLEL!
            s1_slot = await self._start_speculative(
                dispatch, s1_text, stage="s1", previous_text=None, attempt_token=attempt_token,
            )
            if self._latch_qualification_requirement(dispatch):
                prefix_qual_task = asyncio.create_task(
                    qualify_reply_prefix(dispatch, s1_text, attempt_token, 1)
                )
                s1_result = await prefix_qual_task
                reply_milestone("prefix_qual_done")
                prefix_qual_task = None
                if not s1_result.approved:
                    self._turn_requires_qualification = True
            else:
                s1_result = ReplyQualification(True)

            safety_action |= s1_result.safety_action
            self._turn_safety_action |= safety_action

            # Decision B2: hold S1 and switch to whole-draft qualification on ANY safety verdict.
            if safety_action:
                async with contextlib.aclosing(
                    self._drain_and_finalize_whole(
                        dispatch, queue, pump_task, s1_text=s1_text, tail_chunks=tail_chunks,
                        stream_done=stream_done, spec_slot=s1_slot, attempt_token=attempt_token,
                        safety_action=True,
                    )
                ) as held:
                    async for event in held:
                        yield event
                return

            if not s1_result.approved:
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                if s1_result.replacement and s1_result.replacement.strip():
                    discard = await self._discard_slot(s1_slot, "replacement_text")
                    if discard is not None:
                        yield discard
                    stable, refreshed, runtime = await self._policy_is_stable(dispatch, 1)
                    if stable:
                        assert refreshed is not None
                        if self._missing_lexical_aborter(refreshed):
                            yield FallbackReply(
                                text=reply_fallback(refreshed.context.locale, refreshed),
                                reason="policy_unavailable",
                                safety_action=safety_action,
                            )
                            return
                        if not abort_draft_prefix(refreshed, s1_result.replacement):
                            yield ReleaseSegment(
                                text=s1_result.replacement,
                                segment_index=0,
                                attempt=1,
                                attempt_id=attempt_token,
                                pcm=None,
                                disposition=None,
                                is_final=True,
                                safety_action=safety_action,
                                previous_text=None,
                            )
                            yield ReleaseComplete(
                                text=s1_result.replacement,
                                attempt=1,
                                truncated=False,
                                safety_action=safety_action,
                            )
                            return
                    elif refreshed is None or not runtime.claim_valid or not runtime.route_valid:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_or_route_changed",
                            safety_action=safety_action,
                        )
                        return
                    elif self._missing_lexical_aborter(refreshed):
                        safety_action |= refreshed.override.safety_action
                        self._turn_safety_action |= safety_action
                        yield FallbackReply(
                            text=reply_fallback(refreshed.context.locale, refreshed),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                        return
                else:
                    discard = await self._discard_slot(s1_slot, "prefix_rejected")
                    if discard is not None:
                        yield discard
                refreshed = await self._refresh_dispatch(2)
                if refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                async with contextlib.aclosing(
                    self._run_whole_attempts(
                        refreshed,
                        start_attempt=2,
                        safety_action=safety_action | refreshed.override.safety_action,
                    )
                ) as retry_iter:
                    async for event in retry_iter:
                        yield event
                return

            # S1 approved by prefix qualifier — recheck policy/route/claim before release!
            stable, refreshed, runtime = await self._policy_is_stable(dispatch, 1)
            s1_pcm: bytes | None = None
            s1_resolved_id: str | None = None
            s1_delivered_binding: SpeculativeBinding | None = None
            if stable and s1_slot is not None and not s1_slot.settled:
                resolved_s1 = await self._resolve_slot(
                    s1_slot,
                    s1_text,
                    attempt_token=attempt_token,
                    dispatch=dispatch,
                    attempt=1,
                    required_policy_revision=s1_policy_revision,
                )
                if resolved_s1.discard is not None:
                    yield resolved_s1.discard
                if not resolved_s1.stable:
                    stable = False
                    refreshed = resolved_s1.refreshed
                    runtime = resolved_s1.runtime
                elif resolved_s1.pcm is not None and resolved_s1.attempt_id is not None:
                    refreshed = resolved_s1.refreshed
                    s1_pcm = resolved_s1.pcm
                    s1_resolved_id = resolved_s1.attempt_id
                    s1_delivered_binding = resolved_s1.delivered_binding
                else:
                    stable, refreshed, runtime = await self._policy_is_stable(dispatch, 1)
            if not stable:
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                discard = await self._discard_slot(s1_slot, "policy_or_route_changed")
                if discard is not None:
                    yield discard
                if refreshed is None or not runtime.claim_valid or not runtime.route_valid:
                    if refreshed is not None:
                        safety_action |= refreshed.override.safety_action
                        self._turn_safety_action |= safety_action
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_or_route_changed",
                        safety_action=safety_action,
                    )
                    return
                safety_action |= refreshed.override.safety_action
                self._turn_safety_action |= safety_action
                if self._missing_lexical_aborter(refreshed):
                    yield FallbackReply(
                        text=reply_fallback(refreshed.context.locale, refreshed),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                if refresh_accepts_attempt(self._refresh) != "none":
                    refreshed = await self._refresh_dispatch(2)
                    if refreshed is None:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                        return
                async with contextlib.aclosing(
                    self._run_whole_attempts(
                        refreshed,
                        start_attempt=2,
                        safety_action=safety_action | refreshed.override.safety_action,
                    )
                ) as retry_iter:
                    async for event in retry_iter:
                        yield event
                return

            if refreshed is None or self._missing_lexical_aborter(refreshed):
                try:
                    await _cancel_task(cast("asyncio.Task[object]", pump_task))
                finally:
                    discard_res = await self._discard_resolved_binding(
                        s1_delivered_binding, "policy_unavailable",
                    )
                if discard_res is not None:
                    yield discard_res
                discard = await self._discard_slot(s1_slot, "policy_unavailable")
                if discard is not None:
                    yield discard
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale, refreshed),
                    reason="policy_unavailable",
                    safety_action=safety_action,
                )
                return

            try:
                decline_reason = await self._opening_release_decline(
                    dispatch, refreshed, s1_text, s1_policy_revision, s1_delivered_binding,
                )
            except Exception:
                discard_err = await self._discard_resolved_binding(
                    s1_delivered_binding, "gate_failed",
                )
                if discard_err is not None:
                    yield discard_err
                raise
            safety_action |= self._turn_safety_action
            if decline_reason == "prefix_aborted" and not safety_action:
                try:
                    await _cancel_task(cast("asyncio.Task[object]", pump_task))
                finally:
                    discard_res = await self._discard_resolved_binding(
                        s1_delivered_binding, "prefix_aborted",
                    )
                if discard_res is not None:
                    yield discard_res
                discard = await self._discard_slot(s1_slot, "prefix_aborted")
                if discard is not None:
                    yield discard
                next_refreshed = await self._refresh_dispatch(2)
                if next_refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(refreshed.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                async with contextlib.aclosing(
                    self._run_whole_attempts(
                        next_refreshed,
                        start_attempt=2,
                        safety_action=safety_action | next_refreshed.override.safety_action,
                    )
                ) as retry_iter:
                    async for event in retry_iter:
                        yield event
                return

            if decline_reason is not None:
                discard = await self._discard_slot(s1_slot, decline_reason)
                if discard is not None:
                    yield discard
                async with contextlib.aclosing(
                    self._drain_and_finalize_whole(
                        dispatch, queue, pump_task, s1_text=s1_text, tail_chunks=tail_chunks,
                        stream_done=stream_done, spec_slot=None, attempt_token=attempt_token,
                        safety_action=safety_action | self._turn_safety_action,
                    )
                ) as held:
                    async for event in held:
                        yield event
                return

            s1_safety = safety_action
            already_final = stream_done and not "".join(tail_chunks).strip()
            released_s1 = True
            try:
                yield ReleaseSegment(
                    text=s1_text,
                    segment_index=0,
                    attempt=1,
                    attempt_id=s1_resolved_id or attempt_token,
                    pcm=s1_pcm,
                    disposition="speculative_delivered" if s1_pcm is not None else None,
                    is_final=already_final,
                    safety_action=s1_safety,
                    previous_text=None,
                )
            finally:
                if s1_delivered_binding is not None:
                    await self._notify_disposition_safe(
                        s1_delivered_binding, "speculative_delivered",
                    )
            if already_final:
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=False,
                    safety_action=s1_safety | self._turn_safety_action,
                )
                return

            # ---------------------------------------------------------------
            # Stage 2: S1 is released. Stream S2..Sn, optionally speculate S2
            # (max 1 unpublished chunk in RAM), run whole-draft qualification,
            # and on tail rejection run one bounded non-prefill tail regen.
            # ---------------------------------------------------------------
            tail_acc = _ClauseAccumulator(self._speech_boundary)
            s2_text: str | None = None
            tail_lexical_abort = False
            tail_stream_error: BaseException | None = None
            policy_changed_midstream = False

            async def _handle_tail_delta(delta: str) -> None:
                nonlocal s2_text, s2_slot, tail_lexical_abort, policy_changed_midstream
                check_due = tail_acc.feed(delta)
                combined_now = _join_prefix_and_tail(s1_text, "".join(tail_chunks))
                if check_due and abort_draft_prefix(dispatch, combined_now):
                    tail_lexical_abort = True
                    return
                if s2_text is None:
                    # A short tail cannot delay the opening that was already released.
                    with reply_timing_scope(None):
                        split = tail_acc.pop_first_sentence()
                    if split is not None:
                        candidate_s2, _rest = split
                        if abort_draft_prefix(dispatch, combined_now):
                            tail_lexical_abort = True
                            return
                        stable_mid, refreshed_mid, _ = await self._policy_is_stable(dispatch, 1)
                        if (
                            not stable_mid
                            or refreshed_mid is None
                            or self._missing_lexical_aborter(refreshed_mid)
                        ):
                            policy_changed_midstream = True
                            return
                        if abort_draft_prefix(refreshed_mid, combined_now):
                            tail_lexical_abort = True
                            return
                        s2_text = candidate_s2
                        s2_slot = await self._start_speculative(
                            dispatch,
                            s2_text,
                            stage="s2",
                            previous_text=s1_text,
                            attempt_token=attempt_token,
                        )

            if tail_chunks:
                await _handle_tail_delta("".join(tail_chunks))
                if tail_lexical_abort or policy_changed_midstream:
                    await _cancel_task(cast("asyncio.Task[object]", pump_task))
                    stream_done = True

            while not stream_done:
                item = await queue.get()
                if isinstance(item, _StreamError):
                    tail_stream_error = item.error
                    stream_done = True
                    break
                if isinstance(item, _StreamEnd):
                    stream_done = True
                    break
                tail_chunks.append(item.delta)
                await _handle_tail_delta(item.delta)
                if tail_lexical_abort or policy_changed_midstream:
                    await _cancel_task(cast("asyncio.Task[object]", pump_task))
                    stream_done = True
                    break

            if policy_changed_midstream:
                discard = await self._discard_slot(s2_slot, "policy_changed")
                if discard is not None:
                    yield discard
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="policy_changed",
                    safety_action=s1_safety | self._turn_safety_action,
                )
                return

            if tail_stream_error is not None and _is_fatal_store_conflict(tail_stream_error):
                discard = await self._discard_slot(s2_slot, "stream_error")
                if discard is not None:
                    yield discard
                raise tail_stream_error

            tail_raw = "".join(tail_chunks)
            tail_text = tail_raw.strip()
            full_draft = _join_prefix_and_tail(s1_text, tail_raw)
            if not tail_lexical_abort and tail_text and abort_draft_prefix(dispatch, full_draft):
                tail_lexical_abort = True

            # Check mid-stream policy/claim/route stability before whole-draft qualification!
            stable_after, _, runtime_after = await self._policy_is_stable(dispatch, 1)
            if not stable_after or runtime_after.policy_revision != s1_policy_revision:
                discard = await self._discard_slot(s2_slot, "policy_changed")
                if discard is not None:
                    yield discard
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="policy_changed",
                    safety_action=s1_safety | self._turn_safety_action,
                )
                return

            if tail_stream_error is None and not tail_lexical_abort and not tail_text:
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=False,
                    safety_action=s1_safety | self._turn_safety_action,
                )
                return

            whole_approved = False
            whole_safety = s1_safety
            refreshed_post: ReplyDispatch | None = None
            if tail_stream_error is None and not tail_lexical_abort:
                if self._latch_qualification_requirement(dispatch):
                    if not reply_qualifiers(dispatch):
                        whole_result = ReplyQualification(False)
                    else:
                        whole_result = await qualify_reply(dispatch, full_draft, attempt_token, 1)
                else:
                    whole_result = ReplyQualification(True)
                self._turn_safety_action |= whole_result.safety_action
                whole_safety = s1_safety | self._turn_safety_action
                stable_post, refreshed_post, runtime_post = await self._policy_is_stable(
                    dispatch, 1,
                )
                whole_safety |= self._turn_safety_action
                if (
                    not stable_post
                    or refreshed_post is None
                    or runtime_post.policy_revision != s1_policy_revision
                    or self._missing_lexical_aborter(refreshed_post)
                ):
                    discard = await self._discard_slot(s2_slot, "policy_changed")
                    if discard is not None:
                        yield discard
                    yield ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="policy_changed",
                        safety_action=whole_safety | self._turn_safety_action,
                    )
                    return
                if whole_result.replacement and whole_result.replacement.strip():
                    if abort_draft_prefix(refreshed_post, whole_result.replacement):
                        tail_lexical_abort = True
                if whole_result.approved and not tail_lexical_abort:
                    whole_approved = True

            if whole_approved:
                s2_stable = True
                s2_dispatch: ReplyDispatch | None = refreshed_post
                orphan_remainder = (
                    tail_text[len(s2_text) :].strip()
                    if s2_text is not None and tail_text.startswith(s2_text)
                    else ""
                )
                coalesce_orphan = False
                if (
                    tts_tail_coalesce_enabled()
                    and s2_slot is not None
                    and not s2_slot.settled
                    and 0 < len(orphan_remainder) < MIN_TAIL_CHARS
                ):
                    # Preserve per-segment language enforcement: never coalesce an orphan
                    # remainder whose detected language diverges from S1 or runtime language.
                    runtime_lang = clamp_language(runtime_post.language, DEFAULT_LANGUAGE)
                    s1_lang = label_language(s1_text, fallback=runtime_lang)
                    remainder_lang = label_language(orphan_remainder, fallback=s1_lang)
                    remainder_confident = label_language(orphan_remainder, fallback="")
                    coalesce_orphan = (
                        remainder_lang in SUPPORTED_LANGUAGES
                        and remainder_lang == s1_lang
                        and (not remainder_confident or remainder_confident == runtime_lang)
                    )
                if coalesce_orphan and s2_slot is not None:
                    discard = await self._discard_slot(s2_slot, "orphan_tail_coalesced")
                    s2_slot = None
                    if discard is not None:
                        yield discard
                    stable_txt, refreshed_txt, runtime_txt = await self._policy_is_stable(
                        dispatch, 1,
                    )
                    s2_stable = (
                        stable_txt and runtime_txt.policy_revision == s1_policy_revision
                    )
                    s2_dispatch = refreshed_txt
                elif (
                    s2_slot is not None
                    and not s2_slot.settled
                    and s2_text is not None
                    and tail_text.startswith(s2_text)
                ):
                    resolved_s2 = await self._resolve_slot(
                        s2_slot,
                        s2_text,
                        attempt_token=attempt_token,
                        dispatch=dispatch,
                        attempt=1,
                        required_policy_revision=s1_policy_revision,
                    )
                    if resolved_s2.discard is not None:
                        yield resolved_s2.discard
                    if not resolved_s2.stable:
                        s2_stable = False
                    elif resolved_s2.pcm is not None and resolved_s2.attempt_id is not None:
                        s2_dispatch = resolved_s2.refreshed
                        if s2_dispatch is None or self._missing_lexical_aborter(s2_dispatch):
                            discard_s2 = await self._discard_resolved_binding(
                                resolved_s2.delivered_binding, "policy_changed",
                            )
                            if discard_s2 is not None:
                                yield discard_s2
                            yield ReleaseComplete(
                                text=s1_text,
                                attempt=1,
                                truncated=True,
                                reason="policy_changed",
                                safety_action=whole_safety | self._turn_safety_action,
                            )
                            return
                        if (
                            abort_draft_prefix(s2_dispatch, full_draft)
                            or (tail_text != full_draft and abort_draft_prefix(s2_dispatch, tail_text))
                            or (s2_text != tail_text and abort_draft_prefix(s2_dispatch, s2_text))
                        ):
                            discard_s2 = await self._discard_resolved_binding(
                                resolved_s2.delivered_binding, "prefix_aborted",
                            )
                            if discard_s2 is not None:
                                yield discard_s2
                            tail_lexical_abort = True
                        else:
                            if not await self._invoke_confirm_release(s2_text, 1):
                                discard_s2 = await self._discard_slot(s2_slot, "release_declined")
                                if discard_s2 is not None:
                                    yield discard_s2
                                yield ReleaseComplete(
                                    text=s1_text, attempt=1, truncated=True,
                                    reason="policy_changed",
                                    safety_action=whole_safety | self._turn_safety_action,
                                )
                                return
                            tail_remainder = tail_text[len(s2_text) :].strip()
                            try:
                                yield ReleaseSegment(
                                    text=s2_text,
                                    segment_index=1,
                                    attempt=1,
                                    attempt_id=resolved_s2.attempt_id,
                                    pcm=resolved_s2.pcm,
                                    disposition="speculative_delivered",
                                    is_final=not tail_remainder,
                                    safety_action=whole_safety,
                                    previous_text=s1_text,
                                )
                            finally:
                                if resolved_s2.delivered_binding is not None:
                                    await self._notify_disposition_safe(
                                        resolved_s2.delivered_binding, "speculative_delivered",
                                    )
                            if tail_remainder:
                                stable_rem, refreshed_rem, runtime_rem = await self._policy_is_stable(
                                    dispatch, 1,
                                )
                                if (
                                    not stable_rem
                                    or refreshed_rem is None
                                    or runtime_rem.policy_revision != s1_policy_revision
                                    or self._missing_lexical_aborter(refreshed_rem)
                                ):
                                    yield ReleaseComplete(
                                        text=_join_prefix_and_tail(s1_text, s2_text),
                                        attempt=1,
                                        truncated=True,
                                        reason="policy_changed",
                                        safety_action=whole_safety | self._turn_safety_action,
                                    )
                                    return
                                if abort_draft_prefix(refreshed_rem, full_draft) or (
                                    tail_remainder != full_draft
                                    and abort_draft_prefix(refreshed_rem, tail_remainder)
                                ):
                                    yield ReleaseComplete(
                                        text=_join_prefix_and_tail(s1_text, s2_text),
                                        attempt=1,
                                        truncated=True,
                                        reason="prefix_aborted",
                                        safety_action=whole_safety | self._turn_safety_action,
                                    )
                                    return
                                if not await self._invoke_confirm_release(tail_remainder, 2):
                                    yield ReleaseComplete(
                                        text=_join_prefix_and_tail(s1_text, s2_text),
                                        attempt=1, truncated=True, reason="policy_changed",
                                        safety_action=whole_safety | self._turn_safety_action,
                                    )
                                    return
                                yield ReleaseSegment(
                                    text=tail_remainder,
                                    segment_index=2,
                                    attempt=1,
                                    attempt_id=attempt_token,
                                    pcm=None,
                                    disposition=None,
                                    is_final=True,
                                    safety_action=whole_safety,
                                    previous_text=s2_text,
                                )
                            yield ReleaseComplete(
                                text=full_draft,
                                attempt=1,
                                truncated=False,
                                safety_action=whole_safety | self._turn_safety_action,
                            )
                            return
                    else:
                        stable_txt, refreshed_txt, runtime_txt = await self._policy_is_stable(
                            dispatch, 1,
                        )
                        s2_stable = (
                            stable_txt and runtime_txt.policy_revision == s1_policy_revision
                        )
                        s2_dispatch = refreshed_txt
                else:
                    discard = await self._discard_slot(s2_slot, "binding_mismatch")
                    if discard is not None:
                        yield discard
                        stable_txt, refreshed_txt, runtime_txt = await self._policy_is_stable(
                            dispatch, 1,
                        )
                        s2_stable = (
                            stable_txt and runtime_txt.policy_revision == s1_policy_revision
                        )
                        s2_dispatch = refreshed_txt
                if not tail_lexical_abort:
                    if (
                        not s2_stable
                        or s2_dispatch is None
                        or self._missing_lexical_aborter(s2_dispatch)
                    ):
                        yield ReleaseComplete(
                            text=s1_text,
                            attempt=1,
                            truncated=True,
                            reason="policy_changed",
                            safety_action=whole_safety | self._turn_safety_action,
                        )
                        return
                    if abort_draft_prefix(s2_dispatch, full_draft) or (
                        tail_text != full_draft and abort_draft_prefix(s2_dispatch, tail_text)
                    ):
                        tail_lexical_abort = True
                    else:
                        if not await self._invoke_confirm_release(tail_text, 1):
                            yield ReleaseComplete(
                                text=s1_text, attempt=1, truncated=True,
                                reason="policy_changed",
                                safety_action=whole_safety | self._turn_safety_action,
                            )
                            return
                        yield ReleaseSegment(
                            text=tail_text,
                            segment_index=1,
                            attempt=1,
                            attempt_id=attempt_token,
                            pcm=None,
                            disposition=None,
                            is_final=True,
                            safety_action=whole_safety,
                            previous_text=s1_text,
                        )
                        yield ReleaseComplete(
                            text=full_draft,
                            attempt=1,
                            truncated=False,
                            safety_action=whole_safety | self._turn_safety_action,
                        )
                        return

            # Tail rejected / lexical hit / stream error: discard S2 RAM PCM and
            # run one bounded non-prefill tail regeneration (attempt=2).
            discard_reason = (
                "prefix_aborted"
                if tail_lexical_abort
                else ("stream_error" if tail_stream_error is not None else "tail_rejected")
            )
            discard = await self._discard_slot(s2_slot, discard_reason)
            if discard is not None:
                yield discard

            async with contextlib.aclosing(
                self._run_tail_regeneration(
                    s1_text=s1_text,
                    s1_policy_revision=s1_policy_revision,
                    s1_safety=whole_safety,
                )
            ) as regen_iter:
                async for event in regen_iter:
                    yield event
        except BaseException as exc:
            if released_s1 and isinstance(exc, Exception) and not _is_fatal_store_conflict(exc):
                discard = await self._discard_slot(s2_slot, "tail_failed")
                if discard is not None:
                    yield discard
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="provider_unavailable"
                    if isinstance(exc, (InferenceRouteUnavailable, ProviderQuotaOrAuthError))
                    else "tail_failed",
                    safety_action=s1_safety | self._turn_safety_action,
                )
                return
            raise
        finally:
            await self._settle_and_drain(
                (s1_slot, s2_slot),
                cast("asyncio.Task[object] | None", prefix_qual_task),
                cast("asyncio.Task[object] | None", pump_task),
            )

    async def _plan_tail_regeneration(
        self,
        *,
        s1_text: str,
        s1_policy_revision: str,
        s1_safety: bool,
        tail_attempt_token: str,
        regen_deadline: float,
    ) -> list[EgressEvent]:
        tail_safety = s1_safety or self._turn_safety_action
        tail_dispatch = await self._refresh_tail_dispatch(s1_text)
        if tail_dispatch is not None:
            tail_safety |= tail_dispatch.override.safety_action
            self._turn_safety_action |= tail_safety
        if (
            tail_dispatch is None
            or tail_dispatch.override.policy_revision != s1_policy_revision
            or tail_dispatch.override.direct_reply is not None
            or tail_dispatch.override.safety_action
            or self._missing_lexical_aborter(tail_dispatch)
        ):
            return [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="policy_changed",
                    safety_action=tail_safety,
                )
            ]

        if not reply_qualifiers(tail_dispatch):
            return [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="tail_regen_unverified",
                    safety_action=tail_safety,
                )
            ]

        try:
            s2_prime = await self._collect_tail(tail_dispatch, deadline=regen_deadline)
        except TimeoutError:
            raise
        except Exception as exc:
            if _is_fatal_store_conflict(exc):
                raise
            return [
                ReleaseComplete(
                    text=s1_text, attempt=1, truncated=True,
                    reason="tail_regen_failed", safety_action=tail_safety | self._turn_safety_action,
                )
            ]
        s2_prime_clean = s2_prime.strip()
        if not s2_prime_clean:
            return [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="tail_regen_empty",
                    safety_action=tail_safety,
                )
            ]

        combined_prime = _join_prefix_and_tail(s1_text, s2_prime_clean)
        if abort_draft_prefix(tail_dispatch, combined_prime):
            return [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="tail_regen_aborted",
                    safety_action=tail_safety,
                )
            ]

        # Always require a whole-draft verdict on S1 + regenerated_tail, even if the
        # attempt-2 override drops requires_draft_qualification.
        tail_qual = await qualify_reply(
            tail_dispatch, combined_prime, tail_attempt_token, 2,
        )
        tail_safety |= tail_qual.safety_action
        self._turn_safety_action |= tail_safety

        refreshed_after = await self._refresh_tail_dispatch(s1_text)
        runtime_after = await self._read_runtime()
        if refreshed_after is not None:
            tail_safety |= refreshed_after.override.safety_action
            self._turn_safety_action |= tail_safety
        still_valid = (
            refreshed_after is not None
            and refreshed_after.context == tail_dispatch.context
            and refreshed_after.override == tail_dispatch.override
            and refreshed_after.override.policy_revision == s1_policy_revision
            and refreshed_after.override.direct_reply is None
            and not refreshed_after.override.safety_action
            and draft_prefix_aborters(refreshed_after) == draft_prefix_aborters(tail_dispatch)
            and not self._missing_lexical_aborter(refreshed_after)
            and runtime_after.claim_valid
            and runtime_after.route_valid
            and runtime_after.policy_revision == s1_policy_revision
        )
        if not still_valid:
            return [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="policy_changed",
                    safety_action=tail_safety,
                )
            ]
        assert refreshed_after is not None
        final_dispatch = refreshed_after
        if reply_qualifiers(refreshed_after) != reply_qualifiers(tail_dispatch):
            if not reply_qualifiers(refreshed_after):
                return [
                    ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="tail_regen_unverified",
                        safety_action=tail_safety,
                    )
                ]
            tail_qual = await qualify_reply(
                refreshed_after, combined_prime, tail_attempt_token, 2,
            )
            tail_safety |= tail_qual.safety_action
            self._turn_safety_action |= tail_safety
            refreshed_final = await self._refresh_tail_dispatch(s1_text)
            runtime_final = await self._read_runtime()
            if refreshed_final is not None:
                tail_safety |= refreshed_final.override.safety_action
                self._turn_safety_action |= tail_safety
            if (
                refreshed_final is None
                or refreshed_final.context != refreshed_after.context
                or refreshed_final.override != refreshed_after.override
                or refreshed_final.override.policy_revision != s1_policy_revision
                or reply_qualifiers(refreshed_final) != reply_qualifiers(refreshed_after)
                or prefix_qualifiers(refreshed_final) != prefix_qualifiers(refreshed_after)
                or draft_prefix_aborters(refreshed_final) != draft_prefix_aborters(refreshed_after)
                or self._missing_lexical_aborter(refreshed_final)
                or not runtime_final.claim_valid
                or not runtime_final.route_valid
                or runtime_final.policy_revision != s1_policy_revision
            ):
                return [
                    ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="policy_changed",
                        safety_action=tail_safety,
                    )
                ]
            final_dispatch = refreshed_final

        if abort_draft_prefix(final_dispatch, combined_prime) or (
            s2_prime_clean != combined_prime
            and abort_draft_prefix(final_dispatch, s2_prime_clean)
        ):
            return [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="tail_regen_aborted",
                    safety_action=tail_safety,
                )
            ]

        if tail_qual.replacement and tail_qual.replacement.strip():
            if abort_draft_prefix(final_dispatch, tail_qual.replacement):
                return [
                    ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="tail_regen_aborted",
                        safety_action=tail_safety or self._turn_safety_action,
                    )
                ]

        if tail_qual.approved:
            return [
                ReleaseSegment(
                    text=s2_prime_clean,
                    segment_index=1,
                    attempt=2,
                    attempt_id=tail_attempt_token,
                    pcm=None,
                    disposition=None,
                    is_final=True,
                    safety_action=tail_safety,
                    previous_text=s1_text,
                ),
                ReleaseComplete(
                    text=combined_prime,
                    attempt=2,
                    truncated=False,
                    safety_action=tail_safety,
                ),
            ]

        return [
            ReleaseComplete(
                text=s1_text,
                attempt=1,
                truncated=True,
                reason="tail_regen_rejected",
                safety_action=tail_safety,
            )
        ]

    async def _run_tail_regeneration(
        self,
        *,
        s1_text: str,
        s1_policy_revision: str,
        s1_safety: bool,
    ) -> AsyncGenerator[EgressEvent]:
        if self._generate_tail is None and not _callable_accepts_continuation(self._stream_attempt):
            yield ReleaseComplete(
                text=s1_text,
                attempt=1,
                truncated=True,
                reason="tail_regen_unavailable",
                safety_action=s1_safety or self._turn_safety_action,
            )
            return

        now = asyncio.get_running_loop().time()
        regen_deadline = (
            min(self._deadline, now + self._tail_regen_timeout_s)
            if self._tail_regen_timeout_s is not None
            else self._deadline
        )
        if now >= regen_deadline:
            yield ReleaseComplete(
                text=s1_text,
                attempt=1,
                truncated=True,
                reason="tail_regen_timeout",
                safety_action=s1_safety or self._turn_safety_action,
            )
            return

        tail_attempt_token = uuid.uuid4().hex
        # Keep asyncio.timeout_at strictly outside any yield so consumer awaits cannot be cancelled.
        events: list[EgressEvent]
        try:
            async with asyncio.timeout_at(regen_deadline):
                events = await self._plan_tail_regeneration(
                    s1_text=s1_text,
                    s1_policy_revision=s1_policy_revision,
                    s1_safety=s1_safety,
                    tail_attempt_token=tail_attempt_token,
                    regen_deadline=regen_deadline,
                )
        except TimeoutError:
            events = [
                ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="tail_regen_timeout",
                    safety_action=s1_safety or self._turn_safety_action,
                )
            ]
        for event in events:
            if isinstance(event, ReleaseSegment) and not await self._invoke_confirm_release(
                event.text, event.segment_index,
            ):
                yield ReleaseComplete(
                    text=s1_text, attempt=1, truncated=True,
                    reason="policy_changed", safety_action=event.safety_action or self._turn_safety_action,
                )
                return
            if isinstance(event, ReleaseComplete) and self._turn_safety_action:
                event = replace(event, safety_action=True)
            yield event

    async def _collect_tail(
        self,
        tail_dispatch: ReplyDispatch,
        *,
        deadline: float | None = None,
    ) -> str:
        close_deadline = self._deadline if deadline is None else deadline
        continuation_prefix = tail_dispatch.context.continuation_prefix
        with reply_dispatch_scope(tail_dispatch), reply_timing_scope(None):
            if self._generate_tail is not None:
                if _callable_accepts_continuation(self._generate_tail):
                    raw = cast(
                        Callable[..., Awaitable[str] | AsyncIterator[str]],
                        self._generate_tail,
                    )(tail_dispatch, continuation_prefix=continuation_prefix)
                else:
                    raw = self._generate_tail(tail_dispatch)
                if isinstance(raw, Awaitable):
                    return await raw
                parts: list[str] = []
                try:
                    async for chunk in raw:
                        parts.append(chunk)
                finally:
                    await _close_async_iter(raw, deadline=close_deadline)
                return "".join(parts)
            if not _callable_accepts_continuation(self._stream_attempt):
                raise RuntimeError("No continuation-capable tail generator configured")
            stream = cast(
                Callable[..., AsyncIterator[str]], self._stream_attempt
            )(tail_dispatch, continuation_prefix=continuation_prefix)
            parts = []
            try:
                async for chunk in stream:
                    parts.append(chunk)
            finally:
                await _close_async_iter(stream, deadline=close_deadline)
            return "".join(parts)

    async def run(self) -> AsyncGenerator[EgressEvent]:
        """Run the holdback gate until terminal release or fallback."""
        dispatch = self._dispatch
        safety_action = dispatch.override.safety_action
        self._turn_safety_action = safety_action
        self._turn_requires_qualification = False
        self._turn_had_qualifier = False
        self._turn_seen_aborters = []
        self._pending_dispositions = []
        self._latch_qualification_requirement(dispatch)
        released_any = False
        released_text = ""
        final_segment_emitted = False
        loop = asyncio.get_running_loop()
        mode = self.effective_mode(dispatch)
        if mode == "prefix_g2":
            iterator = self._run_prefix_g2(dispatch, safety_action=safety_action)
        else:
            iterator = self._run_whole_attempts(
                dispatch, start_attempt=1, safety_action=safety_action,
            )
        try:
            async with contextlib.aclosing(iterator) as events:
                while True:
                    if not final_segment_emitted and loop.time() >= self._deadline:
                        raise TimeoutError
                    try:
                        # Scope timeout strictly to advancing the gate, never across yield.
                        if final_segment_emitted:
                            event = await anext(events)
                        else:
                            async with asyncio.timeout_at(self._deadline):
                                event = await anext(events)
                    except StopAsyncIteration:
                        break
                    if isinstance(event, ReleaseSegment):
                        released_any = True
                        if event.is_final:
                            final_segment_emitted = True
                        safety_action |= event.safety_action
                        released_text = (
                            _join_prefix_and_tail(released_text, event.text)
                            if released_text
                            else event.text
                        )
                    yield event
                    if isinstance(event, (ReleaseComplete, FallbackReply)):
                        break
        except (InferenceRouteUnavailable, ProviderQuotaOrAuthError):
            final_safety = safety_action or self._turn_safety_action
            if released_any:
                yield ReleaseComplete(
                    text=released_text,
                    attempt=1,
                    truncated=True,
                    reason="provider_unavailable",
                    safety_action=final_safety,
                )
            else:
                yield FallbackReply(
                    text=unavailable_reply(dispatch.context.locale, dispatch),
                    reason="provider_unavailable",
                    safety_action=final_safety,
                )
        except Exception as exc:
            if _is_fatal_store_conflict(exc):
                raise
            final_safety = safety_action or self._turn_safety_action
            if released_any:
                yield ReleaseComplete(
                    text=released_text,
                    attempt=1,
                    truncated=True,
                    reason="deadline_exceeded" if isinstance(exc, TimeoutError) else "gate_failed",
                    safety_action=final_safety,
                )
            else:
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale, dispatch),
                    reason="deadline_exceeded" if isinstance(exc, TimeoutError) else "gate_failed",
                    safety_action=final_safety,
                )
        finally:
            if self._active_slots:
                remaining = tuple(self._active_slots)
                self._active_slots.clear()
                await self._settle_and_drain(remaining)
            if self._pending_dispositions:
                leftover = tuple(self._pending_dispositions)
                self._pending_dispositions.clear()
                await self._notify_dispositions_safe(leftover, "speculative_discarded")


__all__ = [
    "MAX_SPECULATIVE_CHARS",
    "DiscardSpeculative",
    "EgressEvent",
    "EgressHoldbackGate",
    "FallbackReply",
    "GateRuntimeState",
    "ReleaseComplete",
    "ReleaseSegment",
    "SpeculativeBinding",
    "SpeculativeTTSRequest",
]
