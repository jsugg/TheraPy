"""The production text turn: one message in, the whole assistant reply out.

This mirrors the voice path's per-turn contract without its streaming machinery:
persist the user's message, refresh the user model, assemble bounded memory, ask
the configured responder, persist the reply. A text client and a voice client
therefore write the same history into the same store and draw on the same memory.
"""

from __future__ import annotations

import asyncio
import sqlite3
import uuid
from collections.abc import Callable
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

#: Bounded hold matching the WebRTC path before answering HTTP text ahead of
#: an earlier still-transcribing voice intake.
_HTTP_VOICE_HOLD_DEADLINE_S = 8.0
_BACKGROUND_OBSERVATION_TASKS: set[asyncio.Task[object]] = set()
_HTTP_VOICE_STILL_TRANSCRIBING_NOTE = (
    "[An earlier voice message from the user is still being transcribed and is not yet "
    "available. Answer what they just typed without guessing what the voice message says "
    "or claiming they did not send one.]"
)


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
        self.responder = responder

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
        generation = self.store.transcript_generation()
        if language is None:
            fallback = clamp_language(label_language(text, DEFAULT_LANGUAGE), DEFAULT_LANGUAGE)
            language = dominant_language(text, fallback)
        active, accepted, text, language = self.store.accept_http_turn(
            session_id, text, language, submission_id=submission_id, expected_generation=generation,
        )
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
        obs_task: asyncio.Task[object] | None = None
        if accepted.inserted:
            # Run observation on an independent background lifecycle so a slow
            # observation write never stretches the 8-second cap or blocks a ready reply.
            def _finish_obs(task: asyncio.Task[object]) -> None:
                _BACKGROUND_OBSERVATION_TASKS.discard(task)
                if not task.cancelled():
                    try:
                        task.exception()
                    except Exception:
                        pass

            obs_task = asyncio.create_task(
                run_in_thread(
                    WorkloadClass.REALTIME,
                    self.model.add_observation,
                    text,
                    session_id=active,
                    language=language,
                    require_stored_session=True,
                    expected_generation=generation,
                )
            )
            _BACKGROUND_OBSERVATION_TASKS.add(obs_task)
            obs_task.add_done_callback(_finish_obs)
        processing_failed = False
        safety_action = False
        last_store_error: Exception | None = None
        while True:
            try:
                if self.store.transcript_generation() != generation:
                    raise StaleTranscriptGenerationError("Transcript changed during admission")
                answer, processing_failed = self.store.resolved_http_reply(active, accepted.turn_id, generation)
                if answer is not None:
                    break
                if self.store.owed_reconnect_reply(active, turn_id=accepted.turn_id) is None:
                    # Re-check canonical membership in case the live worker committed a
                    # combined reply right between the two reads.
                    answer, processing_failed = self.store.resolved_http_reply(
                        active, accepted.turn_id, generation
                    )
                    if answer is not None:
                        break
                    raise AnswerMembershipConflict("The HTTP question is no longer eligible")
                now_mono = loop.time()
                remaining = deadline - now_mono
                if remaining <= 0:
                    answer, processing_failed = self.store.resolved_http_reply(
                        active, accepted.turn_id, generation
                    )
                    if answer is not None:
                        break
                    if last_store_error is not None:
                        raise last_store_error
                    raise AnswerMembershipConflict("The HTTP question already has an active attempt")
                allow_pending_voice = now_mono >= voice_hold_deadline
                attempt = uuid.uuid4().hex
                provider_budget = min(remaining, FOREGROUND_REPLY_DEADLINE_S)
                admitted = self.store.admit_reconnect_answer(
                    active, accepted.turn_id, attempt,
                    hold_seconds=min(remaining, provider_budget + voice_commit_wait_s(CONNECT_TIMEOUT_S)),
                    refund_window_seconds=warm_timeout_s(), expected_generation=generation,
                    oldest_first=True, allow_earlier_pending_voice=allow_pending_voice,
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
                        typed_pseq=typed_pseq,
                    )
                except _ProviderAttemptFailed:
                    continue
                break
            sleep_for = min(0.05, remaining)
            if not allow_pending_voice:
                sleep_for = min(sleep_for, max(0.0, voice_hold_deadline - now_mono))
            await asyncio.sleep(sleep_for)
        if obs_task is not None and not obs_task.done():
            # Give a fast local observation write a brief grace without blocking
            # delivery of a ready reply behind a stalled observation.
            try:
                await asyncio.wait_for(asyncio.shield(obs_task), timeout=0.05)
            except (TimeoutError, Exception):
                pass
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
    ) -> tuple[VoiceReplyWriteResult, bool]:
        dispatched = False
        safety_action = False
        account = current_account.get()
        owner = account.account_id if account else DEFAULT_ACCOUNT_ID
        admitted_pending_voice = self.store.consume_admitted_pending_voice(attempt)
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

                advisory_pending: bool | None = None
                if allow_pending_voice:
                    if typed_pseq is None:
                        pseq_ok, retry_pseq = await _bounded_advisory(
                            self.store.turn_presentation_seq, session_id, turn_id
                        )
                        if pseq_ok and retry_pseq is not None:
                            typed_pseq = retry_pseq
                    if typed_pseq is not None:
                        pending_ok, has_pending = await _bounded_advisory(
                            self.store.has_earlier_pending_voice_intakes,
                            session_id,
                            typed_pseq,
                        )
                        if pending_ok:
                            advisory_pending = bool(has_pending)

                async with asyncio.timeout_at(deadline):
                    history, history_has_pending_voice = self._history_with_pending_voice(
                        session_id, before_turn_id=turn_id
                    )
                    # Derive the pending-recording instruction from the same
                    # canonical state as the provider history (and the admission
                    # transaction), never contradicting already-transcribed words
                    # or inventing a recording in a text-only conversation.
                    voice_still_transcribing = bool(
                        allow_pending_voice
                        and history_has_pending_voice
                        and (
                            advisory_pending
                            if advisory_pending is not None
                            else bool(admitted_pending_voice)
                        )
                    )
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
            with track_display_delivery():
                answer = self.store.commit_answer(
                    session_id, turn_id, "text", language, reply,
                    reconnect_token=attempt, expected_generation=generation,
                )
            if answer.inserted and answer.verdict == "won":
                wake_assistant_commit(AssistantTurnCommit(owner, generation, session_id, answer.turn_id, safety_action))
            return answer, safety_action and answer.verdict == "won"
        finally:
            # A successful commit consumes the token. A losing or interrupted
            # attempt can release only its own reservation.
            with track_display_delivery():
                failure = self.store.release_reconnect_answer(
                    session_id, turn_id, attempt, language=language, never_dispatched=not dispatched,
                )
            if failure is not None:
                wake_assistant_commit(AssistantTurnCommit(owner, generation, session_id, failure[0]))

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
