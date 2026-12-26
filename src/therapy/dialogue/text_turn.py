"""The production text turn: one message in, the whole assistant reply out.

This mirrors the voice path's per-turn contract without its streaming machinery:
persist the user's message, refresh the user model, assemble bounded memory, ask
the configured responder, persist the reply. A text client and a voice client
therefore write the same history into the same store and draw on the same memory.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass
from typing import cast

from therapy import extensions
from therapy.accounts.scope import current_account
from therapy.dialogue import responder as responder_module
from therapy.dialogue.dispatch import (
    ReplyDispatch,
    admit_provider,
    qualified_reply_outcome,
    reply_fallback,
    resolve_reply_dispatch,
    safety_takes_over,
    unavailable_reply,
)
from therapy.dialogue.handoff import run_with_handoff_guard
from therapy.dialogue.language_choice import (
    dominant_language,
    label_language,
    names_its_language,
)
from therapy.dialogue.llm_transport import llm_request_scope
from therapy.dialogue.policy import request_crisis_country
from therapy.dialogue.publication import reserve_display
from therapy.dialogue.responder import Message, TextResponder
from therapy.extensions import (
    AssistantTurnCommit,
    InferenceRouteUnavailable,
    ProviderQuotaOrAuthError,
    ReplyPolicyContext,
    safety_action_turns,
)
from therapy.inference.client import warm_timeout_s
from therapy.inference_routing import canonical_account_id, resolve_chat_route
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.context import empty_turn_context as _empty_turn_context
from therapy.knowledge.crisis import check_reply_safety
from therapy.knowledge.embeddings import (
    RECALL_REQUEST_SHARE,
    recall_deadline,
    recall_priority,
)
from therapy.knowledge.insight import (
    deferred_insight_delivery,
    expected_insight_generation,
    reflection_surfaced_in_reply,
)
from therapy.knowledge.memory_search import MemorySearch, searching_memory
from therapy.knowledge.user_model import UserModel
from therapy.lifecycle import wake_assistant_commit
from therapy.memory import MemoryStore
from therapy.memory.store import (
    CONNECT_TIMEOUT_S,
    AnswerMembershipConflict,
    BlockingUserTurn,
    StaleTranscriptGenerationError,
    StaleVoiceIntakeClaimError,
    TurnWriteResult,
    VoiceReplyWriteResult,
    track_display_delivery,
)
from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread
from therapy.perception.stt import DEFAULT_LANGUAGE, clamp_language
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.recovery_policy import (
    FOREGROUND_REPLY_DEADLINE_S,
    VOICE_RECOVERY_ATTEMPTS,
    recognized_reply_observation_s,
    voice_commit_wait_s,
)

#: Fail-soft recall bound matching the live voice path so slow or unavailable
#: recall degrades to an empty memory note instead of failing the HTTP turn.
_TEXT_RECALL_DEADLINE_S = 1.5
#: Bounded hold matching the WebRTC path before answering HTTP text ahead of
#: an earlier still-transcribing voice intake.
_HTTP_VOICE_HOLD_DEADLINE_S = 8.0
#: Bounded grace waiting for an earlier live reply stream to finish before
#: proceeding with its committed on-air prefix projected into history.
_HTTP_LIVE_STREAM_HOLD_DEADLINE_S = 2.0
_BACKGROUND_OBSERVATION_TASKS: set[asyncio.Task[object]] = set()
_BACKGROUND_RELEASE_TASKS: set[asyncio.Task[object]] = set()
_HTTP_VOICE_STILL_TRANSCRIBING_NOTE = (
    "[An earlier voice message from the user is still being transcribed and is not yet "
    "available. Answer what they just typed without guessing what the voice message says "
    "or claiming they did not send one.]"
)


def _release_with_retry_sync(
    release_fn: Callable[[], tuple[int, str] | None],
    *,
    owner: str,
    generation: str,
    session_id: str,
) -> None:
    """Execute reservation release synchronously on a worker thread, retrying past SQLite timeouts."""
    retry_deadline = (
        time.monotonic()
        + FOREGROUND_REPLY_DEADLINE_S
        + voice_commit_wait_s(CONNECT_TIMEOUT_S)
        + 15.0
    )
    delay_s = 0.1
    attempt_num = 0
    while True:
        attempt_num += 1
        try:
            failure = release_fn()
        except (OSError, sqlite3.Error) as err:
            remaining = retry_deadline - time.monotonic()
            if remaining <= 0:
                emit_event(
                    "text_turn.release_failed",
                    severity=logging.ERROR,
                    component="dialogue",
                    operation="release_reconnect_answer",
                    outcome="exhausted",
                    session_id=session_id,
                    error_type=type(err).__name__,
                    retry_count=attempt_num,
                )
                return
            emit_event(
                "text_turn.release_retry",
                severity=logging.WARNING,
                component="dialogue",
                operation="release_reconnect_answer",
                outcome="retry",
                session_id=session_id,
                error_type=type(err).__name__,
                retry_count=attempt_num,
            )
            time.sleep(min(delay_s, remaining))
            delay_s = min(delay_s * 2, 1.0)
            continue
        except BaseException as err:
            emit_event(
                "text_turn.release_failed",
                severity=logging.ERROR,
                component="dialogue",
                operation="release_reconnect_answer",
                outcome="error",
                session_id=session_id,
                error_type=type(err).__name__,
            )
            return
        if failure is not None:
            wake_assistant_commit(
                AssistantTurnCommit(owner, generation, session_id, failure[0])
            )
        return


def _schedule_background_release(
    release_fn: Callable[[], tuple[int, str] | None],
    *,
    owner: str,
    generation: str,
    session_id: str,
) -> asyncio.Task[object]:
    async def _run() -> None:
        try:
            # Run the complete bounded retry loop inside the worker thread so
            # event-loop shutdown / coroutine cancellation while SQLite is locked
            # cannot abort retries before the competing writer releases.
            await asyncio.to_thread(
                _release_with_retry_sync,
                release_fn,
                owner=owner,
                generation=generation,
                session_id=session_id,
            )
        except RuntimeError:
            # Default executor is already shut down: finish release on a
            # dedicated non-daemon thread so the reservation is never stranded.
            threading.Thread(
                target=_release_with_retry_sync,
                args=(release_fn,),
                kwargs={
                    "owner": owner,
                    "generation": generation,
                    "session_id": session_id,
                },
                name="text-turn-release-shutdown",
            ).start()

    task: asyncio.Task[object] = asyncio.create_task(_run())
    _BACKGROUND_RELEASE_TASKS.add(task)

    def _done(finished: asyncio.Task[object]) -> None:
        _BACKGROUND_RELEASE_TASKS.discard(finished)
        if not finished.cancelled():
            with suppress(BaseException):
                exc = finished.exception()
                if exc is not None:
                    emit_event(
                        "text_turn.release_failed",
                        severity=logging.ERROR,
                        component="dialogue",
                        operation="release_reconnect_answer",
                        outcome="error",
                        session_id=session_id,
                        error_type=type(exc).__name__,
                    )

    task.add_done_callback(_done)
    return task


def _schedule_background_observation(
    obs_fn: Callable[[], int | None],
    *,
    session_id: str,
) -> asyncio.Task[object]:
    """Enqueue a durable turn observation off-loop, retrying past transient SQLite locks."""

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        retry_deadline = (
            loop.time()
            + FOREGROUND_REPLY_DEADLINE_S
            + voice_commit_wait_s(CONNECT_TIMEOUT_S)
            + 15.0
        )
        delay_s = 0.05
        attempt_num = 0
        while True:
            attempt_num += 1
            try:
                await run_in_thread(WorkloadClass.REALTIME, obs_fn)
                return
            except (OSError, sqlite3.Error) as err:
                remaining = retry_deadline - loop.time()
                if remaining <= 0:
                    emit_event(
                        "text_turn.observation_failed",
                        severity=logging.ERROR,
                        component="dialogue",
                        operation="add_observation",
                        outcome="exhausted",
                        session_id=session_id,
                        error_type=type(err).__name__,
                        retry_count=attempt_num,
                    )
                    return
                emit_event(
                    "text_turn.observation_retry",
                    severity=logging.WARNING,
                    component="dialogue",
                    operation="add_observation",
                    outcome="retry",
                    session_id=session_id,
                    error_type=type(err).__name__,
                    retry_count=attempt_num,
                )
                await asyncio.sleep(min(delay_s, remaining))
                delay_s = min(delay_s * 2, 0.5)

    task: asyncio.Task[object] = asyncio.create_task(_run())
    _BACKGROUND_OBSERVATION_TASKS.add(task)

    def _done(finished: asyncio.Task[object]) -> None:
        _BACKGROUND_OBSERVATION_TASKS.discard(finished)
        if not finished.cancelled():
            with suppress(BaseException):
                exc = finished.exception()
                if exc is not None:
                    emit_event(
                        "text_turn.observation_failed",
                        severity=logging.ERROR,
                        component="dialogue",
                        operation="add_observation",
                        outcome="error",
                        session_id=session_id,
                        error_type=type(exc).__name__,
                    )

    task.add_done_callback(_done)
    return task


def _hosted_nowhere(_owner: str, _session_id: str) -> bool:
    return False


@dataclass(frozen=True)
class TextTurnResult:
    """One completed text turn: the session it belongs to and the whole reply."""

    session_id: str
    reply: str
    answer_id: int
    generation: str
    deferred: bool = False
    display_token: str | None = None
    processing_failed: bool = False
    safety_action: bool = False


class _ProviderAttemptFailed(Exception):
    """A counted HTTP provider attempt ended without usable words."""


def _resolve_hosting_guard(
    is_session_hosted: Callable[[str, str], bool] | None,
    hosting_guard: Callable[[], AbstractContextManager[object]] | None,
) -> Callable[[], AbstractContextManager[object]] | None:
    """Discover a reentrant hosting guard matching `is_session_hosted` when omitted."""
    if hosting_guard is not None or is_session_hosted is None:
        return hosting_guard
    direct = getattr(is_session_hosted, "hosting_lock", None)
    if callable(direct):
        return cast("Callable[[], AbstractContextManager[object]]", direct)
    owner = getattr(is_session_hosted, "__self__", None)
    owned = getattr(owner, "hosting_lock", None)
    if callable(owned):
        return cast("Callable[[], AbstractContextManager[object]]", owned)
    return None


class TextTurnService:
    """Run one text turn against the shared store, model and assembled memory."""

    def __init__(
        self,
        *,
        store: MemoryStore | None = None,
        model: UserModel | None = None,
        context: ContextAssembler | None = None,
        responder: TextResponder | None = None,
        is_session_hosted: Callable[[str, str], bool] | None = None,
        hosting_guard: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> None:
        self.model = model or UserModel()
        self.store = store or MemoryStore(self.model.data_dir)
        self.context = context or ContextAssembler(self.model, self.store)
        self.responder = responder
        self._is_session_hosted = is_session_hosted or _hosted_nowhere
        self._hosting_guard = _resolve_hosting_guard(is_session_hosted, hosting_guard)

    async def turn(
        self,
        text: str,
        language: str | None,
        *,
        session_id: str | None = None,
        receipt_after_response: bool = False,
        submission_id: str | None = None,
        http_receipts: bool = False,
    ) -> TextTurnResult:
        """Persist the message, assemble memory, answer, and persist the reply."""
        generation = await run_in_thread(
            WorkloadClass.REALTIME, self.store.transcript_generation
        )
        follow_words: tuple[str | None] | None = None
        if language is None:
            known = await run_in_thread(WorkloadClass.REALTIME, self.store.usual_user_language)
            fallback = clamp_language(label_language(text, ""), known or DEFAULT_LANGUAGE)
            language = dominant_language(text, fallback)
            if not names_its_language(text):
                follow_words = (known,)
        accept_future = asyncio.ensure_future(
            run_in_thread(
                WorkloadClass.REALTIME,
                self.store.accept_http_turn,
                session_id,
                text,
                language,
                submission_id=submission_id,
                expected_generation=generation,
            )
        )
        try:
            active, accepted, text, language = await asyncio.shield(accept_future)
        except asyncio.CancelledError:
            def _schedule_late_obs(
                done: asyncio.Future[tuple[str, TurnWriteResult, str, str]],
            ) -> None:
                with suppress(BaseException):
                    if done.cancelled():
                        return
                    late_active, late_accepted, late_text, late_lang = done.result()
                    if late_accepted.observation_completed:
                        return
                    _schedule_background_observation(
                        lambda: self.model.add_observation(
                            late_text,
                            session_id=late_active,
                            language=late_lang,
                            client_turn_id=f"http-turn:{late_active}:{late_accepted.turn_id}",
                            require_stored_session=True,
                            expected_generation=generation,
                            adopt_unkeyed=late_accepted.legacy_observation,
                            source_turn_id=late_accepted.turn_id,
                        ),
                        session_id=late_active,
                    )

            accept_future.add_done_callback(_schedule_late_obs)
            raise
        loop = asyncio.get_running_loop()
        accepted_at = loop.time()
        voice_hold_deadline = accepted_at + _HTTP_VOICE_HOLD_DEADLINE_S
        observation_s = recognized_reply_observation_s()
        deadline = accepted_at + observation_s
        stream_hold_deadline = accepted_at + min(
            _HTTP_LIVE_STREAM_HOLD_DEADLINE_S, max(0.0, observation_s * 0.25)
        )

        async def _retry_store_read[T](
            fn: Callable[..., T],
            *args: object,
            read_deadline: float | None = None,
            **kwargs: object,
        ) -> tuple[bool, T | None]:
            bound = deadline if read_deadline is None else min(deadline, read_deadline)
            delay_s = 0.02
            while True:
                rem = bound - loop.time()
                if rem <= 0:
                    return False, None
                try:
                    async with asyncio.timeout(rem):
                        return True, await run_in_thread(
                            WorkloadClass.REALTIME, fn, *args, **kwargs
                        )
                except TimeoutError:
                    return False, None
                except (OSError, sqlite3.Error):
                    rem = bound - loop.time()
                    if rem <= 0:
                        return False, None
                    await asyncio.sleep(min(delay_s, rem))
                    delay_s = min(delay_s * 2, 0.1)

        # Enqueue the observation with a durable per-turn identity immediately after
        # durable acceptance (before any await that can be cancelled), retrying past
        # transient SQLite write contention. Restrict unkeyed adoption strictly to
        # legacy pre-migration turns (observation_state IS NULL) so retrying a fresh
        # turn can never steal an unrelated earlier unkeyed observation. One writer:
        # each write records earlier pending turns first, in the same transaction.
        if not accepted.observation_completed:
            obs_task = _schedule_background_observation(
                lambda: self.model.add_observation(
                    text,
                    session_id=active,
                    language=language,
                    client_turn_id=f"http-turn:{active}:{accepted.turn_id}",
                    require_stored_session=True,
                    expected_generation=generation,
                    adopt_unkeyed=accepted.legacy_observation,
                    source_turn_id=accepted.turn_id,
                ),
                session_id=active,
            )
        else:
            obs_task = _schedule_background_observation(
                lambda: self.model.drain_pending_turn_observations(
                    before_turn_id=accepted.turn_id,
                    expected_generation=generation,
                ),
                session_id=active,
            )

        # Bound optional presentation-sequence lookup off the event loop so a slow
        # or persistently busy read never stalls peer routes (/health), never
        # consumes the observation budget, and falls back to the committed position.
        pseq_deadline = min(deadline, accepted_at + min(0.25, _HTTP_VOICE_HOLD_DEADLINE_S * 0.25))
        pseq_ok, typed_pseq = await _retry_store_read(
            self.store.turn_presentation_seq,
            active,
            accepted.turn_id,
            read_deadline=pseq_deadline,
        )
        if not pseq_ok or typed_pseq is None:
            typed_pseq = accepted.presentation_seq
        account_for_release = current_account.get()
        owner_for_release = (
            account_for_release.account_id
            if account_for_release
            else DEFAULT_ACCOUNT_ID
        )

        def _reap_hosted() -> bool:
            return self._is_session_hosted(owner_for_release, active)

        processing_failed = False
        safety_action = False
        last_store_error: Exception | None = None
        unadmitted_polls = 0
        while True:
            try:
                current_gen = await run_in_thread(
                    WorkloadClass.REALTIME, self.store.transcript_generation
                )
                if current_gen != generation:
                    raise StaleTranscriptGenerationError("Transcript changed during admission")
                answer, processing_failed = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self.store.resolved_http_reply,
                    active,
                    accepted.turn_id,
                    generation,
                )
                if answer is not None:
                    break
                owed = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self.store.owed_reconnect_reply,
                    active,
                    turn_id=accepted.turn_id,
                    reap_queue_display=_reap_hosted,
                )
                if owed is None:
                    # Re-check canonical membership in case the live worker committed a
                    # combined reply right between the two reads.
                    answer, processing_failed = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.resolved_http_reply,
                        active,
                        accepted.turn_id,
                        generation,
                    )
                    if answer is not None:
                        break
                    raise AnswerMembershipConflict("The HTTP question is no longer eligible")
                now_mono = loop.time()
                remaining = deadline - now_mono
                if remaining <= 0:
                    answer, processing_failed = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.resolved_http_reply,
                        active,
                        accepted.turn_id,
                        generation,
                    )
                    if answer is not None:
                        break
                    if last_store_error is not None:
                        raise last_store_error
                    raise AnswerMembershipConflict("The HTTP question already has an active attempt")
                allow_pending_voice = now_mono >= voice_hold_deadline
                allow_active_streams = now_mono >= stream_hold_deadline
                attempt = uuid.uuid4().hex
                provider_budget = min(remaining, FOREGROUND_REPLY_DEADLINE_S)
                hold_s = min(
                    remaining, provider_budget + voice_commit_wait_s(CONNECT_TIMEOUT_S)
                )
                admitted = await self._admit_attempt(
                    active, accepted.turn_id, attempt,
                    language=language, hold_seconds=hold_s,
                    refund_window_seconds=warm_timeout_s(),
                    expected_generation=generation,
                    allow_earlier_pending_voice=allow_pending_voice,
                    allow_earlier_active_streams=allow_active_streams,
                    reap_queue_display=_reap_hosted,
                )
                last_store_error = None
            except (OSError, sqlite3.Error) as store_error:
                last_store_error = store_error
                rem = deadline - loop.time()
                if rem <= 0:
                    raise
                await asyncio.sleep(min(0.05, rem))
                continue
            if admitted:
                # Immediately enter _answer so EVERY post-admission await (including
                # optional advisory reads) is covered by release_reconnect_answer cleanup.
                try:
                    answer, safety_action = await self._answer(
                        active, accepted.turn_id, text, language, generation, attempt,
                        loop.time() + provider_budget,
                        allow_pending_voice=allow_pending_voice,
                        allow_active_streams=allow_active_streams,
                        typed_pseq=typed_pseq,
                        follow_words=follow_words,
                    )
                except _ProviderAttemptFailed:
                    continue
                break
            unadmitted_polls += 1
            if unadmitted_polls >= 2:
                # This question used every attempt and its last worker died:
                # settle it now so the caller reads its failure instead of 409.
                own_retired = False
                with suppress(OSError, sqlite3.Error):
                    if await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.is_turn_exhausted,
                        active,
                        accepted.turn_id,
                    ):
                        own_retired = await run_in_thread(
                            WorkloadClass.REALTIME,
                            self._retire_exhausted,
                            active,
                            accepted.turn_id,
                            generation,
                            owner_for_release,
                            True,
                            reap_queue_display=_reap_hosted,
                        )
                if own_retired:
                    continue
                # Settle or answer the exact question oldest-first admission waits
                # behind when nobody else can: a worker that died after commit, on
                # either transport, or an exhausted head whose lease ran out. Its
                # answer is read from history, so it queues no display event that
                # would hold this reply back.
                blocking: BlockingUserTurn | None = None
                with suppress(OSError, sqlite3.Error):
                    blocking = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.oldest_blocking_user_turn,
                        active,
                        before_turn_id=accepted.turn_id,
                        allow_earlier_active_streams=allow_active_streams,
                        reap_queue_display=_reap_hosted,
                    )
                now_wall = time.time()
                if blocking is None or blocking.has_active_stream:
                    pass
                elif blocking.reconnect_attempt_count >= VOICE_RECOVERY_ATTEMPTS and (
                    blocking.reconnect_attempt_expires is None
                    or blocking.reconnect_attempt_expires <= now_wall
                ):
                    blocker_retired = False
                    with suppress(OSError, sqlite3.Error):
                        blocker_retired = await run_in_thread(
                            WorkloadClass.REALTIME,
                            self._retire_exhausted,
                            active,
                            blocking.turn_id,
                            generation,
                            owner_for_release,
                            False,
                            reap_queue_display=_reap_hosted,
                        )
                    if blocker_retired:
                        continue
                elif (
                    blocking.reconnect_attempt_token is not None
                    and blocking.reconnect_attempt_expires is not None
                    and blocking.reconnect_attempt_expires > now_wall
                ):
                    pass
                elif (
                    blocking.modality == "text"
                    and not (
                        (blocking.client_turn_id or "").startswith("webrtc-text:")
                        and self._is_session_hosted(owner_for_release, active)
                    )
                ) or (
                    # Transcribed live speech nobody hosts; a recording stays
                    # with its intake recovery, which answers it aloud.
                    blocking.modality == "voice"
                    and not blocking.intake_owned
                    and not self._is_session_hosted(owner_for_release, active)
                ):
                    e_id, e_text, e_lang = blocking.turn_id, blocking.text, blocking.language
                    e_pseq = blocking.presentation_seq
                    e_rem = deadline - loop.time()
                    if e_rem > 0:
                        e_attempt = uuid.uuid4().hex
                        e_budget = min(e_rem, FOREGROUND_REPLY_DEADLINE_S)
                        e_hold = min(
                            e_rem, e_budget + voice_commit_wait_s(CONNECT_TIMEOUT_S)
                        )
                        try:
                            e_admitted = await self._admit_attempt(
                                active, e_id, e_attempt,
                                language=e_lang, hold_seconds=e_hold,
                                refund_window_seconds=warm_timeout_s(),
                                expected_generation=generation,
                                allow_earlier_pending_voice=allow_pending_voice,
                                allow_earlier_active_streams=allow_active_streams,
                                track_display=False,
                                reap_queue_display=_reap_hosted,
                            )
                        except (OSError, sqlite3.Error):
                            e_admitted = False
                        if e_admitted:
                            # A live writer may still commit the canonical answer
                            # first; this request then reads it like any other.
                            with suppress(
                                _ProviderAttemptFailed,
                                AnswerMembershipConflict,
                                StaleVoiceIntakeClaimError,
                            ):
                                await self._answer(
                                    active,
                                    e_id,
                                    e_text,
                                    e_lang,
                                    generation,
                                    e_attempt,
                                    loop.time() + e_budget,
                                    allow_pending_voice=allow_pending_voice,
                                    allow_active_streams=allow_active_streams,
                                    typed_pseq=e_pseq,
                                    track_display=False,
                                )
                            continue
            sleep_for = min(0.05, remaining)
            if not allow_pending_voice:
                sleep_for = min(sleep_for, max(0.0, voice_hold_deadline - now_mono))
            if not allow_active_streams:
                sleep_for = min(sleep_for, max(0.0, stream_hold_deadline - now_mono))
            await asyncio.sleep(sleep_for)
        if not obs_task.done():
            # Give the local observation write a bounded grace without blocking
            # delivery of a ready reply behind a stalled observation.
            with suppress(TimeoutError, Exception):
                await asyncio.wait_for(asyncio.shield(obs_task), timeout=1.0)
        if not safety_action:
            account = current_account.get()
            owner = account.account_id if account else DEFAULT_ACCOUNT_ID
            safety_action = answer.turn_id in safety_action_turns(owner, active)
        async def _reconcile_unhosted_promoted() -> None:
            if not self._is_session_hosted(owner_for_release, active):
                with suppress(OSError, sqlite3.Error):
                    await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.defer_orphaned_promoted_displays,
                        active,
                        before_answer_id=answer.turn_id,
                        expected_generation=generation,
                        should_defer=lambda: not self._is_session_hosted(
                            owner_for_release, active
                        ),
                        hosting_guard=self._hosting_guard,
                    )

        await _reconcile_unhosted_promoted()
        state, token = await reserve_display(
            self.store,
            active,
            answer.turn_id,
            generation,
            recover_head=_reconcile_unhosted_promoted,
            http_receipts=http_receipts,
        )
        if state == "reserved":
            if receipt_after_response:
                return TextTurnResult(
                    active, answer.text, answer.turn_id, generation,
                    display_token=token, processing_failed=processing_failed, safety_action=safety_action,
                )
            handed_off = await run_in_thread(
                WorkloadClass.REALTIME,
                self.store.acknowledge_answer_display,
                active,
                answer.turn_id,
                token,
                generation,
            )
        else:
            handed_off = state != "deferred"
        return TextTurnResult(
            session_id=active, reply=answer.text if handed_off else "",
            answer_id=answer.turn_id, generation=generation, deferred=not handed_off,
            processing_failed=processing_failed, safety_action=handed_off and safety_action,
        )

    async def _admit_attempt(
        self,
        session_id: str,
        turn_id: int,
        attempt: str,
        *,
        language: str,
        hold_seconds: float,
        refund_window_seconds: float,
        expected_generation: str,
        allow_earlier_pending_voice: bool = False,
        allow_earlier_active_streams: bool = False,
        track_display: bool = True,
        reap_queue_display: bool | Callable[[], bool],
    ) -> bool:
        """Reserve an attempt off-loop and release/refund it if cancelled before transfer."""
        admit_lock = threading.Lock()
        admit_acquired = False
        admit_cancelled = False
        admit_released = False
        account = current_account.get()
        owner = account.account_id if account else DEFAULT_ACCOUNT_ID

        def _release_abandoned() -> tuple[int, str] | None:
            with track_display_delivery(track_display):
                return self.store.release_reconnect_answer(
                    session_id,
                    turn_id,
                    attempt,
                    language=language,
                    never_dispatched=True,
                    reap_queue_display=lambda: self._is_session_hosted(owner, session_id),
                )

        def _admit_worker() -> bool:
            nonlocal admit_acquired, admit_released
            acquired = self.store.admit_reconnect_answer(
                session_id,
                turn_id,
                attempt,
                hold_seconds=hold_seconds,
                refund_window_seconds=refund_window_seconds,
                expected_generation=expected_generation,
                oldest_first=True,
                allow_earlier_pending_voice=allow_earlier_pending_voice,
                allow_earlier_active_streams=allow_earlier_active_streams,
                reap_queue_display=reap_queue_display,
            )
            if not acquired:
                return False
            with admit_lock:
                admit_acquired = True
                must_release = admit_cancelled and not admit_released
                if must_release:
                    admit_released = True
            if must_release:
                # Run retryable release directly on this already-running worker
                # thread so cancellation cleanup survives running loops, draining
                # default executors, and already-closed loops identically.
                _release_with_retry_sync(
                    _release_abandoned,
                    owner=owner,
                    generation=expected_generation,
                    session_id=session_id,
                )
                return False
            return True

        try:
            return await run_in_thread(WorkloadClass.REALTIME, _admit_worker)
        except BaseException:
            with admit_lock:
                admit_cancelled = True
                must_release = admit_acquired and not admit_released
                if must_release:
                    admit_released = True
            if must_release:
                _schedule_background_release(
                    _release_abandoned,
                    owner=owner,
                    generation=expected_generation,
                    session_id=session_id,
                )
            raise

    async def _answer(
        self, session_id: str, turn_id: int, text: str, language: str,
        generation: str, attempt: str, deadline: float,
        *,
        allow_pending_voice: bool = False,
        allow_active_streams: bool = False,
        typed_pseq: int | None = None,
        track_display: bool = True,
        follow_words: tuple[str | None] | None = None,
    ) -> tuple[VoiceReplyWriteResult, bool]:
        dispatched = False
        committed = False
        safety_action = False
        cancelled_in_answer = False
        account = current_account.get()
        owner = account.account_id if account else DEFAULT_ACCOUNT_ID

        def _answer_reap_hosted() -> bool:
            return self._is_session_hosted(owner, session_id)

        self.store.consume_admitted_pending_voice(attempt)
        try:
            if extensions.worker_policies():
                owner = await asyncio.to_thread(canonical_account_id, owner, self.store.data_dir)
            try:
                loop = asyncio.get_running_loop()

                async def _bounded_advisory[T](
                    fn: Callable[..., T],
                    *args: object,
                    budget_s: float = 0.25,
                ) -> tuple[bool, T | None]:
                    bound = min(deadline, loop.time() + budget_s)
                    delay_s = 0.02
                    while True:
                        rem = bound - loop.time()
                        if rem <= 0:
                            return False, None
                        try:
                            async with asyncio.timeout(rem):
                                return True, await run_in_thread(
                                    WorkloadClass.REALTIME, fn, *args
                                )
                        except TimeoutError:
                            return False, None
                        except (OSError, sqlite3.Error):
                            rem = bound - loop.time()
                            if rem <= 0:
                                return False, None
                            await asyncio.sleep(min(delay_s, rem))
                            delay_s = min(delay_s * 2, 0.1)

                if allow_pending_voice:
                    if typed_pseq is None:
                        pseq_ok, retry_pseq = await _bounded_advisory(
                            self.store.turn_presentation_seq, session_id, turn_id
                        )
                        if pseq_ok and retry_pseq is not None:
                            typed_pseq = retry_pseq
                    if typed_pseq is not None:
                        await _bounded_advisory(
                            self.store.has_earlier_pending_voice_intakes,
                            session_id,
                            typed_pseq,
                        )

                def _read_memory_revision() -> tuple[object, ...]:
                    from therapy.knowledge import user_model as user_model_mod

                    with self.model._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                        return user_model_mod.owner_memory_revision(conn)

                async with asyncio.timeout_at(deadline):
                    # Wait briefly while an earlier unexpired stream is still live
                    # so a short finishing stream lands its full final text. Once
                    # the bounded hold passes (or when already admitted behind a
                    # live stream), proceed immediately: the history snapshot below
                    # projects the live stream's committed on-air text atomically
                    # in the same WAL read view so the responder never misses S1
                    # and never stalls until the admission deadline (HTTP 409).
                    stream_wait_until = (
                        loop.time()
                        if allow_active_streams
                        else min(
                            deadline,
                            loop.time()
                            + min(
                                _HTTP_LIVE_STREAM_HOLD_DEADLINE_S,
                                max(0.0, deadline - loop.time()) * 0.5,
                            ),
                        )
                    )
                    while loop.time() < stream_wait_until:
                        earlier_streams = await run_in_thread(
                            WorkloadClass.REALTIME,
                            self.store.earlier_active_reply_streams,
                            session_id,
                            turn_id,
                            reap_queue_display=_answer_reap_hosted,
                        )
                        if not earlier_streams:
                            break
                        rem_stream = stream_wait_until - loop.time()
                        if rem_stream <= 0:
                            break
                        await asyncio.sleep(min(0.05, rem_stream))
                    history, history_has_pending_voice = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self._history_with_pending_voice,
                        session_id,
                        before_turn_id=turn_id,
                        reap_queue_display=_answer_reap_hosted,
                    )
                    if history_has_pending_voice:
                        history.append({
                            "role": "system", "content": _HTTP_VOICE_STILL_TRANSCRIBING_NOTE,
                        })
                    rev_before_recall = await run_in_thread(
                        WorkloadClass.REALTIME, _read_memory_revision
                    )
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError("Admitted reply deadline elapsed before recall")
                recall_budget = min(_TEXT_RECALL_DEADLINE_S, remaining)
                try:
                    async with asyncio.timeout(recall_budget):
                        with (
                            recall_priority("live_recall"),
                            recall_deadline(recall_budget * RECALL_REQUEST_SHARE),
                            deferred_insight_delivery(expected_generation=generation),
                        ):
                            context = await run_in_thread(
                                WorkloadClass.REALTIME,
                                self.context.assemble,
                                text,
                                session_id,
                                require_stored_session=True,
                            )
                except Exception as recall_error:
                    emit_event(
                        "text_turn.recall_degraded",
                        component="dialogue",
                        operation="recall",
                        outcome="degraded",
                        session_id=session_id,
                        error_type=type(recall_error).__name__,
                    )
                    context = _empty_turn_context()

                def _check_session_state() -> tuple[str, bool, bool]:
                    return (
                        self.store.transcript_generation(),
                        self.store.session_deleted(session_id),
                        self.store.has_session(session_id),
                    )

                gen_after, deleted_after, exists_after = await run_in_thread(
                    WorkloadClass.REALTIME, _check_session_state
                )
                if gen_after != generation:
                    raise StaleTranscriptGenerationError(
                        "Transcript changed during recall"
                    )
                if deleted_after or not exists_after:
                    raise AnswerMembershipConflict(
                        "Conversation deleted during recall"
                    )
                persona = await run_in_thread(
                    WorkloadClass.REALTIME, self.store.session_persona, session_id
                )

                async def resolve() -> ReplyDispatch | None:
                    style_val, explicitly_set = await run_in_thread(
                        WorkloadClass.REALTIME, self.store.get_conversation_style_state
                    )
                    return resolve_reply_dispatch(ReplyPolicyContext(
                        account_id=owner,
                        session_id=session_id, locale=language, country=request_crisis_country.get(),
                        style=style_val, style_user_set=explicitly_set, user_text=text,
                        user_turn_id=turn_id, generation=generation,
                    ))

                used_context: TurnContext = context

                async def _current_context() -> TurnContext:
                    nonlocal used_context
                    if await run_in_thread(
                        WorkloadClass.REALTIME, self.store.transcript_generation
                    ) != generation:
                        raise StaleTranscriptGenerationError(
                            "Transcript changed before provider dispatch"
                        )
                    current_rev = await run_in_thread(
                        WorkloadClass.REALTIME, _read_memory_revision
                    )
                    gen_now, deleted_now, exists_now = await run_in_thread(
                        WorkloadClass.REALTIME, _check_session_state
                    )
                    if str(current_rev[0]) != generation or gen_now != generation:
                        raise StaleTranscriptGenerationError(
                            "Transcript changed before provider dispatch"
                        )
                    if deleted_now or not exists_now:
                        raise AnswerMembershipConflict(
                            "Conversation deleted before provider dispatch"
                        )
                    live_rev = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.verify_turn_admission,
                        session_id,
                        generation,
                    )
                    handoff_rev = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.confirm_responder_handoff,
                        session_id,
                        generation,
                    )
                    if (
                        current_rev != rev_before_recall
                        or live_rev != rev_before_recall
                        or handoff_rev != rev_before_recall
                    ):
                        used_context = _empty_turn_context()
                    else:
                        used_context = context
                    return used_context

                async def _about_person(*, withheld: bool) -> str:
                    with suppress(OSError, sqlite3.Error):
                        return await run_in_thread(
                            WorkloadClass.REALTIME, self.store.person_note, turn_id, withheld=withheld,
                        )
                    return ""

                dispatch = await resolve()

                async def generate(
                    effective: ReplyDispatch | None,
                    *,
                    extra_system_note: str | None = None,
                ) -> str:
                    nonlocal dispatched, used_context
                    route = await resolve_chat_route(owner) if self.responder is None else None
                    self.context.local_model = (
                        route.provider if route else os.environ.get("THERAPY_LLM")
                    ) == "ollama"
                    responder = self.responder
                    if responder is None:
                        responder = (
                            responder_module.make_text_responder()
                            if route is None
                            else responder_module.make_text_responder(route)
                        )
                    if effective is not None and route is None:
                        check = getattr(responder, "check_policy", None)
                        if callable(check):
                            check()
                        else:
                            admit_provider(effective, None, metadata_only_supported=False)
                    style = (
                        effective.context.style if effective is not None
                        else await run_in_thread(WorkloadClass.REALTIME, self.store.get_conversation_style)
                    )
                    about_person = await _about_person(withheld=safety_takes_over(effective))
                    active_context = await _current_context()
                    call_history = (
                        [*history, {"role": "system", "content": extra_system_note}]
                        if extra_system_note
                        else history
                    )

                    def _invoke(handoff_rev: tuple[str, int, int]):
                        nonlocal dispatched, used_context
                        if handoff_rev != rev_before_recall:
                            used_context = _empty_turn_context()
                        else:
                            used_context = active_context
                        if loop.time() >= deadline:
                            raise TimeoutError("Admitted reply deadline elapsed before dispatch")
                        dispatched = True
                        asked: TurnContext = used_context
                        if follow_words is not None:
                            asked = {**asked, "follow_words": follow_words[0]}
                        if about_person:
                            asked = {**asked, "about_person": about_person}
                        return responder.respond(
                            text, asked, history=call_history, language=language,
                            persona=persona, style=style,
                        )

                    search = (
                        await run_in_thread(
                            WorkloadClass.REALTIME, self._memory_search, text, session_id
                        )
                        if (effective is None or effective.override.allow_memory_search)
                        else None
                    )
                    with llm_request_scope(owner, "chat", deadline), searching_memory(search):
                        return await run_with_handoff_guard(
                            lambda: self.store.hold_responder_handoff(session_id, generation),
                            _invoke,
                            run_worker=run_in_thread,
                        )

                if dispatch is None:
                    try:
                        async with asyncio.timeout_at(deadline):
                            reply = await generate(None)
                            violations = check_reply_safety(reply)
                            if violations:
                                emit_event(
                                    "dialogue.reply_safety_regeneration",
                                    severity=logging.WARNING,
                                    component="dialogue",
                                    operation="reply_safety",
                                    outcome="retry",
                                    session_id=session_id,
                                )
                                correction = (
                                    "[Reply safety correction: your previous draft violated a safety boundary ("
                                    + ", ".join(violations)
                                    + "). Rewrite your reply in your own warm, calm, human voice without "
                                    "encouraging self-harm, naming methods, or promising secrecy.]"
                                )
                                reply = await generate(None, extra_system_note=correction)
                                if check_reply_safety(reply):
                                    reply = reply_fallback(language)
                    except (InferenceRouteUnavailable, ProviderQuotaOrAuthError):
                        reply = unavailable_reply(language)
                else:
                    outcome = await qualified_reply_outcome(dispatch, generate, resolve, deadline=deadline)
                    reply, safety_action = outcome.text, outcome.safety_action
                    if safety_action:
                        await _about_person(withheld=True)
                if not reply.strip():
                    raise ValueError("Provider returned an empty HTTP reply")
            except Exception as error:
                if not dispatched:
                    raise
                emit_event(
                    "text_turn.provider_failed", component="dialogue", operation="answer",
                    outcome="retry", session_id=session_id, error_type=type(error).__name__,
                )
                raise _ProviderAttemptFailed from error
            wrote = language if follow_words is None else clamp_language(label_language(reply, language), language)

            def _commit() -> VoiceReplyWriteResult:
                with track_display_delivery(track_display):
                    return self.store.commit_answer(
                        session_id, turn_id, "text", wrote, reply,
                        reconnect_token=attempt, expected_generation=generation,
                        reap_queue_display=_answer_reap_hosted,
                    )

            answer = await run_in_thread(WorkloadClass.REALTIME, _commit)
            committed = answer.verdict == "won"
            if answer.inserted and answer.verdict == "won":
                pending_resolution = used_context.get("resolution")
                if pending_resolution is not None:
                    res_state = pending_resolution["state"]
                    if res_state in ("confirmed", "rejected", "snoozed"):
                        await run_in_thread(
                            WorkloadClass.REALTIME,
                            self.context.insights.commit_resolution,
                            pending_resolution["id"],
                            res_state,
                            session_id,
                            expected_generation=generation,
                            reply_turn_id=answer.turn_id,
                            user_text=text,
                        )
                pending_insight = used_context.get("insight")
                if pending_insight is not None:
                    if reflection_surfaced_in_reply(
                        answer.text or reply,
                        pending_insight,
                        embedder=self.context.embedder,
                    ):
                        await run_in_thread(
                            WorkloadClass.REALTIME,
                            self.context.insights.commit_delivery,
                            pending_insight["insight_id"],
                            pending_insight["delivery_token"],
                            session_id,
                            require_stored_session=True,
                            expected_generation=generation,
                            delivery_turn_id=answer.turn_id,
                        )
                    elif pending_insight["insight_id"].startswith("__unsynced__:"):
                        # Keep unsurfaced proposals queued (never delivered) on the decided write path.
                        def _sync_unsurfaced() -> None:
                            with expected_insight_generation(generation):
                                self.context.insights.sync_proposals()

                        await run_in_thread(WorkloadClass.REALTIME, _sync_unsurfaced)
                wake_assistant_commit(AssistantTurnCommit(owner, generation, session_id, answer.turn_id, safety_action))
            return answer, safety_action and answer.verdict == "won"
        except asyncio.CancelledError:
            cancelled_in_answer = True
            raise
        finally:
            if not committed:
                # A successful commit consumes the token. A losing or interrupted
                # attempt releases only its own reservation off the event loop and
                # retains retry ownership across transient SQLite write contention.
                never_dispatched = not dispatched

                def _release() -> tuple[int, str] | None:
                    with track_display_delivery(track_display):
                        return self.store.release_reconnect_answer(
                            session_id,
                            turn_id,
                            attempt,
                            language=language,
                            never_dispatched=never_dispatched,
                            reap_queue_display=_answer_reap_hosted,
                        )

                release_task = _schedule_background_release(
                    _release,
                    owner=owner,
                    generation=generation,
                    session_id=session_id,
                )
                if cancelled_in_answer:
                    with suppress(asyncio.CancelledError):
                        await asyncio.wait({release_task}, timeout=0.05)
                else:
                    await asyncio.shield(release_task)

    def _retire_exhausted(
        self,
        session_id: str,
        turn_id: int,
        generation: str,
        owner: str,
        track_display: bool,
        *,
        reap_queue_display: bool | Callable[[], bool] | None = None,
    ) -> bool:
        resolved_reap: bool | Callable[[], bool] = (
            (lambda: self._is_session_hosted(owner, session_id))
            if reap_queue_display is None
            else reap_queue_display
        )
        failure = self.store.retire_exhausted_reconnect_answer(
            session_id,
            turn_id=turn_id,
            expected_generation=generation,
            track_display=track_display,
            reap_queue_display=resolved_reap,
        )
        if failure is None:
            return False
        wake_assistant_commit(AssistantTurnCommit(owner, generation, session_id, failure[0]))
        return True

    def _memory_search(self, topic: str, session_id: str) -> MemorySearch | None:
        if not self.store.get_memory_search():
            return None

        async def search(arguments: Mapping[str, object]) -> str:
            with recall_priority("live_recall"), recall_deadline(_TEXT_RECALL_DEADLINE_S):
                return await run_in_thread(
                    WorkloadClass.REALTIME, self.context.search_conversations, arguments,
                    topic=topic, session_id=session_id,
                )

        return MemorySearch(search)

    def _history_with_pending_voice(
        self,
        session_id: str,
        *,
        before_turn_id: int,
        reap_queue_display: bool | Callable[[], bool],
    ) -> tuple[list[Message], bool]:
        turns, has_pending = self.store.resolved_http_history_with_pending_voice(
            session_id, before_turn_id, reap_queue_display=reap_queue_display
        )
        return (
            [
                {"role": str(turn["role"]), "content": str(turn["text"])}
                for turn in turns
                if turn["text"]
            ],
            has_pending,
        )


__all__ = ["TextTurnResult", "TextTurnService"]
