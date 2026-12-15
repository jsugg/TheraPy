"""The production text turn: one message in, the whole assistant reply out.

This mirrors the voice path's per-turn contract without its streaming machinery:
persist the user's message, refresh the user model, assemble bounded memory, ask
the configured responder, persist the reply. A text client and a voice client
therefore write the same history into the same store and draw on the same memory.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from therapy import extensions
from therapy.accounts.scope import current_account
from therapy.dialogue import responder as responder_module
from therapy.dialogue.dispatch import (
    ReplyDispatch,
    admit_provider,
    qualified_reply_outcome,
    resolve_reply_dispatch,
    unavailable_reply,
)
from therapy.dialogue.language_choice import dominant_language, label_language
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
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.embeddings import recall_priority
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

#: Bounded hold matching the WebRTC path before answering HTTP text ahead of
#: an earlier still-transcribing voice intake.
_HTTP_VOICE_HOLD_DEADLINE_S = 8.0
_BACKGROUND_OBSERVATION_TASKS: set[asyncio.Task[object]] = set()
_BACKGROUND_RELEASE_TASKS: set[asyncio.Task[object]] = set()
_HTTP_VOICE_STILL_TRANSCRIBING_NOTE = (
    "[An earlier voice message from the user is still being transcribed and is not yet "
    "available. Answer what they just typed without guessing what the voice message says "
    "or claiming they did not send one.]"
)


def _schedule_background_release(
    release_fn: Callable[[], tuple[int, str] | None],
    *,
    owner: str,
    generation: str,
    session_id: str,
) -> asyncio.Task[object]:
    """Run reservation release off the event loop, retrying past transient SQLite lock contention."""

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
                failure = await asyncio.to_thread(release_fn)
            except (OSError, sqlite3.Error) as err:
                remaining = retry_deadline - loop.time()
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
                await asyncio.sleep(min(delay_s, remaining))
                delay_s = min(delay_s * 2, 0.5)
                continue
            if failure is not None:
                wake_assistant_commit(
                    AssistantTurnCommit(owner, generation, session_id, failure[0])
                )
            return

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
    ) -> None:
        self.model = model or UserModel()
        self.store = store or MemoryStore(self.model.data_dir)
        self.context = context or ContextAssembler(self.model, self.store)
        self.responder = responder
        self._is_session_hosted = is_session_hosted or _hosted_nowhere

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
        if language is None:
            fallback = clamp_language(label_language(text, DEFAULT_LANGUAGE), DEFAULT_LANGUAGE)
            language = dominant_language(text, fallback)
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
        deadline = accepted_at + recognized_reply_observation_s()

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
                attempt = uuid.uuid4().hex
                provider_budget = min(remaining, FOREGROUND_REPLY_DEADLINE_S)
                hold_s = min(
                    remaining, provider_budget + voice_commit_wait_s(CONNECT_TIMEOUT_S)
                )
                admit_future = asyncio.ensure_future(
                    run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.admit_reconnect_answer,
                        active,
                        accepted.turn_id,
                        attempt,
                        hold_seconds=hold_s,
                        refund_window_seconds=warm_timeout_s(),
                        expected_generation=generation,
                        oldest_first=True,
                        allow_earlier_pending_voice=allow_pending_voice,
                    )
                )
                try:
                    admitted = await asyncio.shield(admit_future)
                except asyncio.CancelledError:
                    def _cleanup_late_admit(
                        done: asyncio.Future[bool],
                        tok: str = attempt,
                    ) -> None:
                        with suppress(BaseException):
                            if not done.cancelled() and done.result():
                                def _release_late() -> tuple[int, str] | None:
                                    with track_display_delivery():
                                        return self.store.release_reconnect_answer(
                                            active,
                                            accepted.turn_id,
                                            tok,
                                            language=language,
                                            never_dispatched=True,
                                        )

                                _schedule_background_release(
                                    _release_late,
                                    owner=owner_for_release,
                                    generation=generation,
                                    session_id=active,
                                )

                    admit_future.add_done_callback(_cleanup_late_admit)
                    raise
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
                        typed_pseq=typed_pseq,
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
                    )
                now_wall = time.time()
                if blocking is None:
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
                        e_admit_future = asyncio.ensure_future(
                            run_in_thread(
                                WorkloadClass.REALTIME,
                                self.store.admit_reconnect_answer,
                                active,
                                e_id,
                                e_attempt,
                                hold_seconds=e_hold,
                                refund_window_seconds=warm_timeout_s(),
                                expected_generation=generation,
                                oldest_first=True,
                                allow_earlier_pending_voice=allow_pending_voice,
                            )
                        )
                        try:
                            e_admitted = await asyncio.shield(e_admit_future)
                        except asyncio.CancelledError:
                            def _cleanup_late_earlier(
                                done: asyncio.Future[bool],
                                tok: str = e_attempt,
                                tid: int = e_id,
                                lang_e: str = e_lang,
                            ) -> None:
                                with suppress(BaseException):
                                    if not done.cancelled() and done.result():
                                        def _rel_e() -> tuple[int, str] | None:
                                            with track_display_delivery(False):
                                                return self.store.release_reconnect_answer(
                                                    active,
                                                    tid,
                                                    tok,
                                                    language=lang_e,
                                                    never_dispatched=True,
                                                )

                                        _schedule_background_release(
                                            _rel_e,
                                            owner=owner_for_release,
                                            generation=generation,
                                            session_id=active,
                                        )

                            e_admit_future.add_done_callback(_cleanup_late_earlier)
                            raise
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
                                    typed_pseq=e_pseq,
                                    track_display=False,
                                )
                            continue
            sleep_for = min(0.05, remaining)
            if not allow_pending_voice:
                sleep_for = min(sleep_for, max(0.0, voice_hold_deadline - now_mono))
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
        state, token = await reserve_display(
            self.store, active, answer.turn_id, generation, http_receipts=http_receipts,
        )
        if state == "reserved":
            if receipt_after_response:
                return TextTurnResult(
                    active, answer.text, answer.turn_id, generation,
                    display_token=token, processing_failed=processing_failed, safety_action=safety_action,
                )
            handed_off = self.store.acknowledge_answer_display(active, answer.turn_id, token, generation)
        else:
            handed_off = state != "deferred"
        return TextTurnResult(
            session_id=active, reply=answer.text if handed_off else "",
            answer_id=answer.turn_id, generation=generation, deferred=not handed_off,
            processing_failed=processing_failed, safety_action=handed_off and safety_action,
        )

    async def _answer(
        self, session_id: str, turn_id: int, text: str, language: str,
        generation: str, attempt: str, deadline: float,
        *,
        allow_pending_voice: bool = False,
        typed_pseq: int | None = None,
        track_display: bool = True,
    ) -> tuple[VoiceReplyWriteResult, bool]:
        dispatched = False
        committed = False
        safety_action = False
        account = current_account.get()
        owner = account.account_id if account else DEFAULT_ACCOUNT_ID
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

                async with asyncio.timeout_at(deadline):
                    history, history_has_pending_voice = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self._history_with_pending_voice,
                        session_id,
                        before_turn_id=turn_id,
                    )
                    # Derive the pending-recording instruction from the exact same
                    # canonical snapshot as the provider history, whether a recording
                    # was retried before or after the 8-second cap, while completed
                    # recordings or text-only sessions never invent one.
                    voice_still_transcribing = bool(history_has_pending_voice)
                    if voice_still_transcribing:
                        history.append(
                            {
                                "role": "system",
                                "content": _HTTP_VOICE_STILL_TRANSCRIBING_NOTE,
                            }
                        )
                    with recall_priority("live_recall"):
                        context = await run_in_thread(
                            WorkloadClass.REALTIME, self.context.assemble, text, session_id,
                            require_stored_session=True,
                        )
                persona = self.store.session_persona(session_id)

                def resolve() -> ReplyDispatch | None:
                    style, explicitly_set = self.store.get_conversation_style_state()
                    return resolve_reply_dispatch(ReplyPolicyContext(
                        account_id=owner,
                        session_id=session_id, locale=language, country=request_crisis_country.get(),
                        style=style, style_user_set=explicitly_set, user_text=text,
                        user_turn_id=turn_id, generation=generation,
                    ))

                dispatch = resolve()
                async def generate(effective: ReplyDispatch | None) -> str:
                    nonlocal dispatched
                    route = await resolve_chat_route(owner) if self.responder is None else None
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
                    dispatched = True
                    with llm_request_scope(owner, "chat", deadline):
                        return await responder.respond(
                            text, context, history=history, language=language, persona=persona,
                            style=effective.context.style if effective else self.store.get_conversation_style(),
                        )

                if dispatch is None:
                    try:
                        async with asyncio.timeout_at(deadline):
                            reply = await generate(None)
                    except (InferenceRouteUnavailable, ProviderQuotaOrAuthError):
                        reply = unavailable_reply(language)
                else:
                    outcome = await qualified_reply_outcome(dispatch, generate, resolve, deadline=deadline)
                    reply, safety_action = outcome.text, outcome.safety_action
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
            def _commit() -> VoiceReplyWriteResult:
                with track_display_delivery(track_display):
                    return self.store.commit_answer(
                        session_id, turn_id, "text", language, reply,
                        reconnect_token=attempt, expected_generation=generation,
                    )

            answer = await run_in_thread(WorkloadClass.REALTIME, _commit)
            committed = answer.verdict == "won"
            if answer.inserted and answer.verdict == "won":
                wake_assistant_commit(AssistantTurnCommit(owner, generation, session_id, answer.turn_id, safety_action))
            return answer, safety_action and answer.verdict == "won"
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
                        )

                release_task = _schedule_background_release(
                    _release,
                    owner=owner,
                    generation=generation,
                    session_id=session_id,
                )
                with suppress(BaseException):
                    await asyncio.wait_for(asyncio.shield(release_task), timeout=0.15)

    def _retire_exhausted(
        self, session_id: str, turn_id: int, generation: str, owner: str, track_display: bool,
    ) -> bool:
        failure = self.store.retire_exhausted_reconnect_answer(
            session_id,
            turn_id=turn_id,
            expected_generation=generation,
            track_display=track_display,
        )
        if failure is None:
            return False
        wake_assistant_commit(AssistantTurnCommit(owner, generation, session_id, failure[0]))
        return True

    def _history_with_pending_voice(
        self, session_id: str, *, before_turn_id: int
    ) -> tuple[list[Message], bool]:
        turns, has_pending = self.store.resolved_http_history_with_pending_voice(
            session_id, before_turn_id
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
