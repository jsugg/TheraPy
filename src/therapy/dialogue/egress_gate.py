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
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Literal, cast

from therapy.dialogue.dispatch import (
    ReplyDispatch,
    ReplyDispatchRefresh,
    abort_draft_prefix,
    invoke_dispatch_refresh,
    qualify_reply,
    qualify_reply_prefix,
    refresh_accepts_attempt,
    reply_dispatch_scope,
    reply_fallback,
    unavailable_reply,
)
from therapy.extensions import (
    InferenceRouteUnavailable,
    ProviderQuotaOrAuthError,
    ReplyQualification,
    TTSUsageDisposition,
)

MAX_SPECULATIVE_CHARS = 350
_PREFIX_CHECK_STRIDE_CHARS = 80
_SENTENCE_END_CHARS = frozenset(".!?。！？\n")
_CLAUSE_CHECK_CHARS = frozenset(".!?。！？,;:—\n")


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
type RuntimeStateProvider = Callable[[], GateRuntimeState | Awaitable[GateRuntimeState]]
type SpeculativeSynthesizer = Callable[[SpeculativeTTSRequest], Awaitable[bytes | None]]
type AttemptStreamer = Callable[[ReplyDispatch], AsyncIterator[str]]
type TailGenerator = Callable[[ReplyDispatch], Awaitable[str] | AsyncIterator[str]]


class _ClauseAccumulator:
    """Incremental boundary detector for synchronous prefix checks and S1 splits."""

    def __init__(self) -> None:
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
    text: str
    task: asyncio.Task[bytes | None]
    settled: bool = False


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


async def _close_async_iter(iterator: AsyncIterator[str]) -> None:
    aclose = getattr(iterator, "aclose", None)
    if callable(aclose):
        result = aclose()
        if isinstance(result, Awaitable):
            await result


async def _cancel_task(task: asyncio.Task[object] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(BaseException):
        await task


def _refresh_accepts_continuation(refresh: Callable[..., object]) -> bool:
    try:
        signature = inspect.signature(refresh)
    except (TypeError, ValueError):
        return False
    return any(
        param.name == "continuation_prefix" or param.kind == inspect.Parameter.VAR_KEYWORD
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
        refreshed = raw(attempt=2, continuation_prefix=continuation_prefix)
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
        on_speculative_disposition: SpeculativeDispositionCallback | None = None,
    ) -> None:
        self._dispatch = dispatch
        self._stream_attempt = stream_attempt
        self._refresh = refresh
        self._check_runtime = check_runtime
        self._deadline = deadline
        self._synthesize_speculative = synthesize_speculative
        self._tts_is_zdr_or_local = tts_is_zdr_or_local
        self._generate_tail = generate_tail
        self._tail_regen_timeout_s = tail_regen_timeout_s
        self._max_speculative_chars = min(max_speculative_chars, MAX_SPECULATIVE_CHARS)
        self._on_disposition = on_speculative_disposition

    async def _read_runtime(self) -> GateRuntimeState:
        raw = self._check_runtime()
        if isinstance(raw, Awaitable):
            return await raw
        return raw

    async def _notify_disposition(
        self,
        binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        if self._on_disposition is None:
            return
        raw = self._on_disposition(binding, disposition)
        if isinstance(raw, Awaitable):
            await raw

    def _can_speculate(self, dispatch: ReplyDispatch) -> bool:
        return (
            dispatch.override.allow_speculative_tts
            and self._tts_is_zdr_or_local
            and self._synthesize_speculative is not None
        )

    async def _start_speculative(
        self,
        dispatch: ReplyDispatch,
        segment_text: str,
        *,
        previous_text: str | None,
    ) -> _SpeculativeSlot | None:
        if not self._can_speculate(dispatch):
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
        binding = SpeculativeBinding(
            attempt_id=uuid.uuid4().hex,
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
            return await synth(request)

        task: asyncio.Task[bytes | None] = asyncio.create_task(_run_synth())
        # Yield once so speculative synthesis enters immediately and overlaps I/O.
        await asyncio.sleep(0)
        return _SpeculativeSlot(binding=binding, text=segment_text, task=task)

    async def _discard_slot(
        self, slot: _SpeculativeSlot | None, reason: str,
    ) -> DiscardSpeculative | None:
        if slot is None or slot.settled:
            return None
        slot.settled = True
        await _cancel_task(cast("asyncio.Task[object]", slot.task))
        await self._notify_disposition(slot.binding, "speculative_discarded")
        return DiscardSpeculative(binding=slot.binding, reason=reason)

    async def _resolve_slot(
        self,
        slot: _SpeculativeSlot | None,
        candidate_text: str,
        runtime: GateRuntimeState,
    ) -> tuple[bytes | None, str | None, DiscardSpeculative | None]:
        """Resolve a speculative slot against the exact approved candidate and runtime."""
        if slot is None or slot.settled:
            return None, None, None
        slot.settled = True
        pcm: bytes | None = None
        try:
            pcm = await slot.task
        except Exception:
            pcm = None
        matches = (
            slot.binding.text_sha256 == _text_sha256(candidate_text)
            and slot.binding.voice == runtime.voice
            and slot.binding.language == runtime.language
            and slot.binding.route_stamp == runtime.route_stamp
            and slot.binding.policy_revision == runtime.policy_revision
        )
        if matches and pcm:
            await self._notify_disposition(slot.binding, "speculative_delivered")
            return pcm, slot.binding.attempt_id, None
        reason = "binding_mismatch" if not matches else "speculative_failed"
        await self._notify_disposition(slot.binding, "speculative_discarded")
        return None, None, DiscardSpeculative(binding=slot.binding, reason=reason)

    def _effective_mode(self, dispatch: ReplyDispatch) -> Literal["whole", "prefix_g2"]:
        if dispatch.override.direct_reply is not None:
            return "whole"
        if dispatch.override.egress_gate_mode != "prefix_g2":
            return "whole"
        if dispatch.override.requires_draft_qualification and any(
            hook.qualify_reply is not None and hook.qualify_reply_prefix is None
            for hook in dispatch.hooks
        ):
            return "whole"
        return "prefix_g2"

    async def _policy_is_stable(
        self,
        dispatch: ReplyDispatch,
        attempt: Literal[1, 2],
    ) -> tuple[bool, ReplyDispatch | None, GateRuntimeState]:
        refreshed = await invoke_dispatch_refresh(self._refresh, attempt)
        runtime = await self._read_runtime()
        stable = (
            refreshed is not None
            and refreshed.context == dispatch.context
            and refreshed.override == dispatch.override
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
    ) -> tuple[list[EgressEvent], ReplyDispatch | None, bool]:
        candidate = dispatch.override.direct_reply
        assert candidate is not None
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
        attempt_token = uuid.uuid4().hex
        if dispatch.override.requires_draft_qualification:
            result = await qualify_reply(dispatch, candidate, attempt_token, attempt)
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
        if stable:
            if result.approved:
                final_safety = safety_action or result.safety_action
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
                            safety_action=final_safety,
                            previous_text=None,
                        ),
                        ReleaseComplete(
                            text=candidate,
                            attempt=attempt,
                            truncated=False,
                            safety_action=final_safety,
                        ),
                    ],
                    None,
                    final_safety,
                )
            if result.replacement and result.replacement.strip():
                final_safety = safety_action or result.safety_action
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
                            safety_action=final_safety,
                            previous_text=None,
                        ),
                        ReleaseComplete(
                            text=result.replacement,
                            attempt=attempt,
                            truncated=False,
                            safety_action=final_safety,
                        ),
                    ],
                    None,
                    final_safety,
                )
            return (
                [
                    FallbackReply(
                        text=reply_fallback(dispatch.context.locale, dispatch),
                        reason="direct_reply_rejected",
                        safety_action=safety_action,
                    )
                ],
                None,
                safety_action,
            )
        if attempt == 1 and refresh_accepts_attempt(self._refresh) != "none":
            refreshed = await invoke_dispatch_refresh(self._refresh, 2)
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
        return [], refreshed, safety_action | refreshed.override.safety_action

    async def _run_whole_attempts(
        self,
        dispatch: ReplyDispatch,
        *,
        start_attempt: Literal[1, 2],
        safety_action: bool,
    ) -> AsyncIterator[EgressEvent]:
        attempts: tuple[Literal[1, 2], ...] = (1, 2) if start_attempt == 1 else (2,)
        for attempt in attempts:
            if dispatch.override.direct_reply is not None:
                events, next_dispatch, safety_action = await self._run_direct_reply(
                    dispatch, attempt, safety_action,
                )
                for event in events:
                    yield event
                if events or next_dispatch is None:
                    return
                dispatch = next_dispatch
                continue

            attempt_token = uuid.uuid4().hex
            chunks: list[str] = []
            accumulator = _ClauseAccumulator()
            s1_text: str | None = None
            spec_slot: _SpeculativeSlot | None = None
            aborted_by_prefix = False
            stream = self._stream_attempt(dispatch)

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
                                spec_slot = await self._start_speculative(
                                    dispatch, s1_text, previous_text=None,
                                )
            except BaseException:
                await _close_async_iter(stream)
                discard = await self._discard_slot(spec_slot, "stream_interrupted")
                if discard is not None:
                    yield discard
                raise
            finally:
                await _close_async_iter(stream)

            try:
                if aborted_by_prefix:
                    discard = await self._discard_slot(spec_slot, "prefix_aborted")
                    if discard is not None:
                        yield discard
                    if attempt == 1:
                        refreshed = await invoke_dispatch_refresh(self._refresh, 2)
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
                        refreshed = await invoke_dispatch_refresh(self._refresh, 2)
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
                        refreshed = await invoke_dispatch_refresh(self._refresh, 2)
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

                if dispatch.override.requires_draft_qualification:
                    result = await qualify_reply(dispatch, full_text, attempt_token, attempt)
                else:
                    result = ReplyQualification(True)

                can_publish = result.approved or bool(result.replacement and result.replacement.strip())
                if can_publish:
                    stable, refreshed, runtime = await self._policy_is_stable(dispatch, attempt)
                    if stable:
                        final_safety = safety_action or result.safety_action
                        if result.approved:
                            if spec_slot is not None and s1_text is not None and full_text.startswith(s1_text):
                                pcm, resolved_id, discard = await self._resolve_slot(
                                    spec_slot, s1_text, runtime,
                                )
                                if discard is not None:
                                    yield discard
                                if pcm is not None and resolved_id is not None:
                                    remainder = full_text[len(s1_text) :].strip()
                                    yield ReleaseSegment(
                                        text=s1_text,
                                        segment_index=0,
                                        attempt=attempt,
                                        attempt_id=resolved_id,
                                        pcm=pcm,
                                        disposition="speculative_delivered",
                                        is_final=not remainder,
                                        safety_action=final_safety,
                                        previous_text=None,
                                    )
                                    if remainder:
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
                                    return
                            else:
                                discard = await self._discard_slot(spec_slot, "binding_mismatch")
                                if discard is not None:
                                    yield discard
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
                            return

                        # Approved via replacement text — MUST discard original speculative RAM PCM!
                        assert result.replacement is not None
                        discard = await self._discard_slot(spec_slot, "replacement_text")
                        if discard is not None:
                            yield discard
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
                        return

                    # Policy, claim, or route changed before publication.
                    discard = await self._discard_slot(spec_slot, "policy_or_route_changed")
                    if discard is not None:
                        yield discard
                    if refreshed is None or not runtime.claim_valid or not runtime.route_valid:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_or_route_changed",
                            safety_action=safety_action,
                        )
                        return
                    if attempt == 1 and refresh_accepts_attempt(self._refresh) != "none":
                        refreshed = await invoke_dispatch_refresh(self._refresh, 2)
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

                # Whole-draft qualification rejected candidate.
                discard = await self._discard_slot(spec_slot, "draft_rejected")
                if discard is not None:
                    yield discard
                refreshed = await invoke_dispatch_refresh(self._refresh, 2)
                if refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                dispatch = refreshed
                safety_action |= dispatch.override.safety_action
            finally:
                if spec_slot is not None and not spec_slot.settled:
                    spec_slot.settled = True
                    await _cancel_task(cast("asyncio.Task[object]", spec_slot.task))
                    await self._notify_disposition(spec_slot.binding, "speculative_discarded")

        yield FallbackReply(
            text=reply_fallback(dispatch.context.locale, dispatch),
            reason="draft_rejected",
            safety_action=safety_action,
        )

    async def _run_prefix_g2(
        self,
        dispatch: ReplyDispatch,
        *,
        safety_action: bool,
    ) -> AsyncIterator[EgressEvent]:
        attempt_token = uuid.uuid4().hex
        queue: asyncio.Queue[_PumpItem] = asyncio.Queue()

        async def _pump() -> None:
            stream = self._stream_attempt(dispatch)
            try:
                with reply_dispatch_scope(dispatch):
                    async for delta in stream:
                        if delta:
                            await queue.put(_StreamChunk(delta))
                await queue.put(_StreamEnd())
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                await queue.put(_StreamError(exc))
            finally:
                await _close_async_iter(stream)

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
            accumulator = _ClauseAccumulator()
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
                    if remainder:
                        tail_chunks.append(remainder)
                    break

            if s1_lexical_abort:
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                refreshed = await invoke_dispatch_refresh(self._refresh, 2)
                if refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                async for event in self._run_whole_attempts(
                    refreshed, start_attempt=2, safety_action=safety_action | refreshed.override.safety_action,
                ):
                    yield event
                return

            if not s1_text:
                # Stream hit EOF without sentence punctuation.
                s1_text = "".join(seen_chunks).strip()
                if not s1_text or abort_draft_prefix(dispatch, s1_text):
                    await _cancel_task(cast("asyncio.Task[object]", pump_task))
                    refreshed = await invoke_dispatch_refresh(self._refresh, 2)
                    if refreshed is None:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                        return
                    async for event in self._run_whole_attempts(
                        refreshed, start_attempt=2, safety_action=safety_action | refreshed.override.safety_action,
                    ):
                        yield event
                    return

            # Launch prefix qualification and speculative TTS(S1) IN PARALLEL!
            s1_slot = await self._start_speculative(dispatch, s1_text, previous_text=None)
            if dispatch.override.requires_draft_qualification:
                prefix_qual_task = asyncio.create_task(
                    qualify_reply_prefix(dispatch, s1_text, attempt_token, 1)
                )
                s1_result = await prefix_qual_task
                prefix_qual_task = None
            else:
                s1_result = ReplyQualification(True)

            if not s1_result.approved:
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                if s1_result.replacement and s1_result.replacement.strip():
                    discard = await self._discard_slot(s1_slot, "replacement_text")
                    if discard is not None:
                        yield discard
                    stable, refreshed, runtime = await self._policy_is_stable(dispatch, 1)
                    if stable:
                        final_safety = safety_action or s1_result.safety_action
                        yield ReleaseSegment(
                            text=s1_result.replacement,
                            segment_index=0,
                            attempt=1,
                            attempt_id=attempt_token,
                            pcm=None,
                            disposition=None,
                            is_final=True,
                            safety_action=final_safety,
                            previous_text=None,
                        )
                        yield ReleaseComplete(
                            text=s1_result.replacement,
                            attempt=1,
                            truncated=False,
                            safety_action=final_safety,
                        )
                        return
                    if refreshed is None or not runtime.claim_valid or not runtime.route_valid:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_or_route_changed",
                            safety_action=safety_action,
                        )
                        return
                else:
                    discard = await self._discard_slot(s1_slot, "prefix_rejected")
                    if discard is not None:
                        yield discard
                refreshed = await invoke_dispatch_refresh(self._refresh, 2)
                if refreshed is None:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_unavailable",
                        safety_action=safety_action,
                    )
                    return
                async for event in self._run_whole_attempts(
                    refreshed, start_attempt=2, safety_action=safety_action | refreshed.override.safety_action,
                ):
                    yield event
                return

            # S1 approved by prefix qualifier — recheck policy/route/claim before release!
            stable, refreshed, runtime = await self._policy_is_stable(dispatch, 1)
            if not stable:
                await _cancel_task(cast("asyncio.Task[object]", pump_task))
                discard = await self._discard_slot(s1_slot, "policy_or_route_changed")
                if discard is not None:
                    yield discard
                if refreshed is None or not runtime.claim_valid or not runtime.route_valid:
                    yield FallbackReply(
                        text=reply_fallback(dispatch.context.locale),
                        reason="policy_or_route_changed",
                        safety_action=safety_action,
                    )
                    return
                if refresh_accepts_attempt(self._refresh) != "none":
                    refreshed = await invoke_dispatch_refresh(self._refresh, 2)
                    if refreshed is None:
                        yield FallbackReply(
                            text=reply_fallback(dispatch.context.locale),
                            reason="policy_unavailable",
                            safety_action=safety_action,
                        )
                        return
                async for event in self._run_whole_attempts(
                    refreshed, start_attempt=2, safety_action=safety_action | refreshed.override.safety_action,
                ):
                    yield event
                return

            s1_pcm, s1_resolved_id, discard = await self._resolve_slot(s1_slot, s1_text, runtime)
            if discard is not None:
                yield discard
            s1_safety = safety_action or s1_result.safety_action
            already_final = stream_done and not "".join(tail_chunks).strip()
            released_s1 = True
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
            if already_final:
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=False,
                    safety_action=s1_safety,
                )
                return

            # ---------------------------------------------------------------
            # Stage 2: S1 is released. Stream S2..Sn, optionally speculate S2
            # (max 1 unpublished chunk in RAM), run whole-draft qualification,
            # and on tail rejection run one bounded non-prefill tail regen.
            # ---------------------------------------------------------------
            tail_acc = _ClauseAccumulator()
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
                    split = tail_acc.pop_first_sentence()
                    if split is not None:
                        candidate_s2, _rest = split
                        if abort_draft_prefix(dispatch, combined_now):
                            tail_lexical_abort = True
                            return
                        stable_mid, _, _ = await self._policy_is_stable(dispatch, 1)
                        if not stable_mid:
                            policy_changed_midstream = True
                            return
                        s2_text = candidate_s2
                        s2_slot = await self._start_speculative(
                            dispatch, s2_text, previous_text=s1_text,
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
                    safety_action=s1_safety,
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
                    safety_action=s1_safety,
                )
                return

            if tail_stream_error is None and not tail_lexical_abort and not tail_text:
                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=False,
                    safety_action=s1_safety,
                )
                return

            whole_approved = False
            whole_safety = s1_safety
            if tail_stream_error is None and not tail_lexical_abort:
                if dispatch.override.requires_draft_qualification:
                    whole_result = await qualify_reply(dispatch, full_draft, attempt_token, 1)
                else:
                    whole_result = ReplyQualification(True)
                stable_post, _, runtime_post = await self._policy_is_stable(dispatch, 1)
                if not stable_post or runtime_post.policy_revision != s1_policy_revision:
                    discard = await self._discard_slot(s2_slot, "policy_changed")
                    if discard is not None:
                        yield discard
                    yield ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="policy_changed",
                        safety_action=s1_safety,
                    )
                    return
                if whole_result.approved:
                    whole_approved = True
                    whole_safety = s1_safety or whole_result.safety_action
                    runtime_after = runtime_post

            if whole_approved:
                if s2_slot is not None and s2_text is not None and tail_text.startswith(s2_text):
                    s2_pcm, s2_resolved_id, discard = await self._resolve_slot(
                        s2_slot, s2_text, runtime_after,
                    )
                    if discard is not None:
                        yield discard
                    if s2_pcm is not None and s2_resolved_id is not None:
                        tail_remainder = tail_text[len(s2_text) :].strip()
                        yield ReleaseSegment(
                            text=s2_text,
                            segment_index=1,
                            attempt=1,
                            attempt_id=s2_resolved_id,
                            pcm=s2_pcm,
                            disposition="speculative_delivered",
                            is_final=not tail_remainder,
                            safety_action=whole_safety,
                            previous_text=s1_text,
                        )
                        if tail_remainder:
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
                            safety_action=whole_safety,
                        )
                        return
                else:
                    discard = await self._discard_slot(s2_slot, "binding_mismatch")
                    if discard is not None:
                        yield discard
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
                    safety_action=whole_safety,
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

            async for event in self._run_tail_regeneration(
                s1_text=s1_text,
                s1_policy_revision=s1_policy_revision,
                s1_safety=s1_safety,
            ):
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
                    safety_action=s1_safety,
                )
                return
            raise
        finally:
            await _cancel_task(cast("asyncio.Task[object]", prefix_qual_task))
            await _cancel_task(cast("asyncio.Task[object]", pump_task))
            for slot in (s1_slot, s2_slot):
                if slot is not None and not slot.settled:
                    slot.settled = True
                    await _cancel_task(cast("asyncio.Task[object]", slot.task))
                    await self._notify_disposition(slot.binding, "speculative_discarded")

    async def _run_tail_regeneration(
        self,
        *,
        s1_text: str,
        s1_policy_revision: str,
        s1_safety: bool,
    ) -> AsyncIterator[EgressEvent]:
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
                safety_action=s1_safety,
            )
            return

        tail_attempt_token = uuid.uuid4().hex
        try:
            async with asyncio.timeout_at(regen_deadline):
                tail_dispatch = await _invoke_tail_refresh(self._refresh, s1_text)
                if (
                    tail_dispatch is None
                    or tail_dispatch.override.policy_revision != s1_policy_revision
                ):
                    yield ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="policy_changed",
                        safety_action=s1_safety,
                    )
                    return

                s2_prime = await self._collect_tail(tail_dispatch)
                s2_prime_clean = s2_prime.strip()
                if not s2_prime_clean:
                    yield ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="tail_regen_empty",
                        safety_action=s1_safety,
                    )
                    return

                combined_prime = _join_prefix_and_tail(s1_text, s2_prime_clean)
                if abort_draft_prefix(tail_dispatch, combined_prime):
                    yield ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="tail_regen_aborted",
                        safety_action=s1_safety,
                    )
                    return

                if tail_dispatch.override.requires_draft_qualification:
                    tail_qual = await qualify_reply(
                        tail_dispatch, combined_prime, tail_attempt_token, 2,
                    )
                else:
                    tail_qual = ReplyQualification(True)

                refreshed_after = await _invoke_tail_refresh(self._refresh, s1_text)
                runtime_after = await self._read_runtime()
                still_valid = (
                    refreshed_after is not None
                    and refreshed_after.context == tail_dispatch.context
                    and refreshed_after.override == tail_dispatch.override
                    and refreshed_after.override.policy_revision == s1_policy_revision
                    and runtime_after.claim_valid
                    and runtime_after.route_valid
                    and runtime_after.policy_revision == s1_policy_revision
                )
                if not still_valid:
                    yield ReleaseComplete(
                        text=s1_text,
                        attempt=1,
                        truncated=True,
                        reason="policy_changed",
                        safety_action=s1_safety,
                    )
                    return

                if tail_qual.approved:
                    final_safety = s1_safety or tail_qual.safety_action
                    yield ReleaseSegment(
                        text=s2_prime_clean,
                        segment_index=1,
                        attempt=2,
                        attempt_id=tail_attempt_token,
                        pcm=None,
                        disposition=None,
                        is_final=True,
                        safety_action=final_safety,
                        previous_text=s1_text,
                    )
                    yield ReleaseComplete(
                        text=combined_prime,
                        attempt=2,
                        truncated=False,
                        safety_action=final_safety,
                    )
                    return

                yield ReleaseComplete(
                    text=s1_text,
                    attempt=1,
                    truncated=True,
                    reason="tail_regen_rejected",
                    safety_action=s1_safety,
                )
        except TimeoutError:
            yield ReleaseComplete(
                text=s1_text,
                attempt=1,
                truncated=True,
                reason="tail_regen_timeout",
                safety_action=s1_safety,
            )
        except Exception as exc:
            if _is_fatal_store_conflict(exc):
                raise
            yield ReleaseComplete(
                text=s1_text,
                attempt=1,
                truncated=True,
                reason="tail_regen_failed",
                safety_action=s1_safety,
            )

    async def _collect_tail(self, tail_dispatch: ReplyDispatch) -> str:
        with reply_dispatch_scope(tail_dispatch):
            if self._generate_tail is not None:
                raw = self._generate_tail(tail_dispatch)
                if isinstance(raw, Awaitable):
                    return await raw
                parts: list[str] = []
                try:
                    async for chunk in raw:
                        parts.append(chunk)
                finally:
                    await _close_async_iter(raw)
                return "".join(parts)
            stream = self._stream_attempt(tail_dispatch)
            parts = []
            try:
                async for chunk in stream:
                    parts.append(chunk)
            finally:
                await _close_async_iter(stream)
            return "".join(parts)

    async def run(self) -> AsyncIterator[EgressEvent]:
        """Run the holdback gate until terminal release or fallback."""
        dispatch = self._dispatch
        safety_action = dispatch.override.safety_action
        released_any = False
        released_text = ""
        try:
            async with asyncio.timeout_at(self._deadline):
                mode = self._effective_mode(dispatch)
                if mode == "prefix_g2":
                    iterator = self._run_prefix_g2(dispatch, safety_action=safety_action)
                else:
                    iterator = self._run_whole_attempts(
                        dispatch, start_attempt=1, safety_action=safety_action,
                    )
                async for event in iterator:
                    if isinstance(event, ReleaseSegment):
                        released_any = True
                        released_text = (
                            _join_prefix_and_tail(released_text, event.text)
                            if released_text
                            else event.text
                        )
                    yield event
        except (InferenceRouteUnavailable, ProviderQuotaOrAuthError):
            if released_any:
                yield ReleaseComplete(
                    text=released_text,
                    attempt=1,
                    truncated=True,
                    reason="provider_unavailable",
                    safety_action=safety_action,
                )
            else:
                yield FallbackReply(
                    text=unavailable_reply(dispatch.context.locale, dispatch),
                    reason="provider_unavailable",
                    safety_action=safety_action,
                )
        except Exception as exc:
            if _is_fatal_store_conflict(exc):
                raise
            if released_any:
                yield ReleaseComplete(
                    text=released_text,
                    attempt=1,
                    truncated=True,
                    reason="deadline_exceeded" if isinstance(exc, TimeoutError) else "gate_failed",
                    safety_action=safety_action,
                )
            else:
                yield FallbackReply(
                    text=reply_fallback(dispatch.context.locale, dispatch),
                    reason="deadline_exceeded" if isinstance(exc, TimeoutError) else "gate_failed",
                    safety_action=safety_action,
                )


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
