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
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass

from therapy.accounts.scope import current_account
from therapy.dialogue.dispatch import (
    ReplyDispatch,
    admit_provider,
    qualified_reply_outcome,
    resolve_reply_dispatch,
)
from therapy.dialogue.handoff import run_with_handoff_guard
from therapy.dialogue.language_choice import dominant_language, label_language
from therapy.dialogue.policy import request_crisis_country
from therapy.dialogue.publication import reserve_display
from therapy.dialogue.responder import Message, TextResponder, make_text_responder
from therapy.dialogue.styles import ConversationStyle
from therapy.extensions import (
    AssistantTurnCommit,
    ReplyPolicyContext,
    safety_action_turns,
)
from therapy.inference.client import warm_timeout_s
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.embeddings import recall_deadline, recall_priority
from therapy.knowledge.insight import (
    deferred_insight_delivery,
    expected_insight_generation,
    reflection_surfaced_in_reply,
)
from therapy.knowledge.user_model import UserModel
from therapy.lifecycle import wake_assistant_commit
from therapy.memory import MemoryStore
from therapy.memory.store import (
    CONNECT_TIMEOUT_S,
    AnswerMembershipConflict,
    StaleTranscriptGenerationError,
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
    recognized_reply_observation_s,
    voice_commit_wait_s,
)

#: Fail-soft recall bound matching the live voice path so slow or unavailable
#: recall degrades to an empty memory note instead of failing the HTTP turn.
_TEXT_RECALL_DEADLINE_S = 1.5
#: Strong references to background cancellation cleanup tasks so Python never
#: collects an in-flight lease release before SQLite finishes it.
_BACKGROUND_RELEASE_TASKS: set[asyncio.Task[object]] = set()


def _release_with_retry_sync(
    release_fn: object,
    *,
    owner: str,
    generation: str,
    session_id: str,
) -> None:
    """Execute reservation release synchronously on a worker thread, retrying past SQLite timeouts."""
    assert callable(release_fn)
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
        if isinstance(failure, tuple) and failure and isinstance(failure[0], int):
            wake_assistant_commit(
                AssistantTurnCommit(owner, generation, session_id, failure[0])
            )
        return


def _schedule_background_release(
    release_fn: object,
    *,
    owner: str,
    generation: str,
    session_id: str,
) -> asyncio.Task[object]:
    async def _run() -> None:
        assert callable(release_fn)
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


def _empty_turn_context() -> TurnContext:
    return {
        "note": None,
        "graph": {
            "identity": [],
            "preferences": [],
            "goals": [],
            "threads": [],
            "never_initiate": [],
            "walk_nodes": [],
            "walk_edges": [],
        },
        "episodes": [],
        "insight": None,
        "resolution": None,
        "research": "",
    }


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
    ) -> None:
        self.model = model or UserModel()
        self.store = store or MemoryStore(self.model.data_dir)
        self.context = context or ContextAssembler(self.model, self.store)
        self.responder = responder or make_text_responder()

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
        active, accepted, text, language = await run_in_thread(
            WorkloadClass.REALTIME,
            self.store.accept_http_turn,
            session_id,
            text,
            language,
            submission_id=submission_id,
            expected_generation=generation,
        )
        if accepted.inserted:
            await run_in_thread(
                WorkloadClass.REALTIME,
                self.model.add_observation,
                text,
                session_id=active,
                language=language,
            )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + recognized_reply_observation_s()
        processing_failed = False
        safety_action = False
        last_store_error: Exception | None = None
        while True:
            try:
                if (
                    await run_in_thread(
                        WorkloadClass.REALTIME, self.store.transcript_generation
                    )
                    != generation
                ):
                    raise StaleTranscriptGenerationError(
                        "Transcript changed during admission"
                    )
                answer, processing_failed = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self.store.resolved_http_reply,
                    active,
                    accepted.turn_id,
                    generation,
                )
                if answer is not None:
                    break
                if (
                    await run_in_thread(
                        WorkloadClass.REALTIME,
                        self.store.owed_reconnect_reply,
                        active,
                        turn_id=accepted.turn_id,
                    )
                    is None
                ):
                    raise AnswerMembershipConflict(
                        "The HTTP question is no longer eligible"
                    )
                remaining = deadline - loop.time()
                if remaining <= 0:
                    if last_store_error is not None:
                        raise last_store_error
                    raise AnswerMembershipConflict(
                        "The HTTP question already has an active attempt"
                    )
                attempt = uuid.uuid4().hex
                provider_budget = min(remaining, FOREGROUND_REPLY_DEADLINE_S)
                hold_seconds = min(
                    remaining, provider_budget + voice_commit_wait_s(CONNECT_TIMEOUT_S)
                )
                refund_window = warm_timeout_s()
                admitted = await self._admit_attempt(
                    active,
                    accepted.turn_id,
                    attempt,
                    language=language,
                    hold_seconds=hold_seconds,
                    refund_window_seconds=refund_window,
                    expected_generation=generation,
                )
                last_store_error = None
            except (OSError, sqlite3.Error) as store_err:
                last_store_error = store_err
                rem = deadline - loop.time()
                if rem <= 0:
                    raise
                await asyncio.sleep(min(0.05, rem))
                continue
            if admitted:
                try:
                    answer, safety_action = await self._answer(
                        active,
                        accepted.turn_id,
                        text,
                        language,
                        generation,
                        attempt,
                        loop.time() + provider_budget,
                    )
                except _ProviderAttemptFailed:
                    continue
                break
            await asyncio.sleep(min(0.05, remaining))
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
    ) -> bool:
        """Reserve an attempt off-loop and release/refund it if cancelled before transfer."""
        admit_lock = threading.Lock()
        admit_acquired = False
        admit_cancelled = False
        admit_released = False
        account = current_account.get()
        owner = account.account_id if account else DEFAULT_ACCOUNT_ID

        def _release_abandoned() -> tuple[int, str] | None:
            with track_display_delivery():
                return self.store.release_reconnect_answer(
                    session_id,
                    turn_id,
                    attempt,
                    language=language,
                    never_dispatched=True,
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
    ) -> tuple[VoiceReplyWriteResult, bool]:
        dispatched = False
        safety_action = False
        cancelled_in_answer = False
        account = current_account.get()
        owner = account.account_id if account else DEFAULT_ACCOUNT_ID
        try:
            try:
                def _read_memory_revision() -> tuple[object, ...]:
                    from therapy.knowledge import user_model as user_model_mod

                    with self.model._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                        return user_model_mod.owner_memory_revision(conn)

                async with asyncio.timeout_at(deadline):
                    history = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self._history,
                        session_id,
                        before_turn_id=turn_id,
                    )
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
                            recall_deadline(recall_budget),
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

                async def _dispatch_with_handoff(
                    active_context: TurnContext,
                    *,
                    style: ConversationStyle,
                ) -> str:
                    nonlocal dispatched, used_context
                    loop = asyncio.get_running_loop()

                    def _invoke(handoff_rev: tuple[str, int, int]):
                        nonlocal dispatched, used_context
                        effective_context = active_context
                        if handoff_rev != rev_before_recall:
                            effective_context = _empty_turn_context()
                            used_context = effective_context
                        if loop.time() >= deadline:
                            raise TimeoutError(
                                "Admitted reply deadline elapsed before dispatch"
                            )
                        dispatched = True
                        return self.responder.respond(
                            text,
                            effective_context,
                            history=history,
                            language=language,
                            persona=persona,
                            style=style,
                        )

                    return await run_with_handoff_guard(
                        lambda: self.store.hold_responder_handoff(
                            session_id, generation
                        ),
                        _invoke,
                        run_worker=run_in_thread,
                    )

                dispatch = await resolve()
                if dispatch is None:
                    style = await run_in_thread(
                        WorkloadClass.REALTIME, self.store.get_conversation_style
                    )
                    async with asyncio.timeout_at(deadline):
                        active_context = await _current_context()
                        reply = await _dispatch_with_handoff(
                            active_context, style=style
                        )
                else:
                    async def generate(effective: ReplyDispatch) -> str:
                        check = getattr(self.responder, "check_policy", None)
                        if callable(check):
                            check()
                        else:
                            admit_provider(effective, None, metadata_only_supported=False)
                        active_context = await _current_context()
                        return await _dispatch_with_handoff(
                            active_context, style=effective.context.style
                        )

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
            def _commit_reply() -> VoiceReplyWriteResult:
                with track_display_delivery():
                    return self.store.commit_answer(
                        session_id,
                        turn_id,
                        "text",
                        language,
                        reply,
                        reconnect_token=attempt,
                        expected_generation=generation,
                    )

            answer = await run_in_thread(WorkloadClass.REALTIME, _commit_reply)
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
            # A successful commit consumes the token. A losing or interrupted
            # attempt can release only its own reservation. When cancelled under
            # an active SQLite writer, schedule background release and give it a
            # brief grace so normal cancellation returns already-released while
            # writer-blocked cancellation never stalls the cancelled caller.
            def _release_attempt() -> tuple[int, str] | None:
                with track_display_delivery():
                    return self.store.release_reconnect_answer(
                        session_id,
                        turn_id,
                        attempt,
                        language=language,
                        never_dispatched=not dispatched,
                    )

            if cancelled_in_answer:
                bg_task = _schedule_background_release(
                    _release_attempt,
                    owner=owner,
                    generation=generation,
                    session_id=session_id,
                )
                with suppress(asyncio.CancelledError):
                    await asyncio.wait({bg_task}, timeout=0.05)
            else:
                try:
                    # Run the complete bounded retry loop inside the worker thread
                    # so cancelling this coroutine while SQLite is already locked
                    # (or a >30s writer outlasting a single timeout) still retries
                    # release through unlock on the worker thread.
                    await asyncio.shield(
                        asyncio.to_thread(
                            _release_with_retry_sync,
                            _release_attempt,
                            owner=owner,
                            generation=generation,
                            session_id=session_id,
                        )
                    )
                except RuntimeError:
                    # Default executor is already shut down: finish release on a
                    # dedicated non-daemon thread so the reservation is never stranded.
                    threading.Thread(
                        target=_release_with_retry_sync,
                        args=(_release_attempt,),
                        kwargs={
                            "owner": owner,
                            "generation": generation,
                            "session_id": session_id,
                        },
                        name="text-turn-release-shutdown",
                    ).start()

    def _history(self, session_id: str, *, before_turn_id: int) -> list[Message]:
        return [
            {"role": str(turn["role"]), "content": str(turn["text"])}
            for turn in self.store.resolved_http_history(session_id, before_turn_id)
            if turn["text"]
        ]


__all__ = ["TextTurnResult", "TextTurnService"]
