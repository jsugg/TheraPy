"""Framework-free asynchronous session finalization orchestration."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, Literal

from therapy.extensions import InferenceRouteUnavailable, ProviderQuotaOrAuthError
from therapy.knowledge import distill as knowledge_distill
from therapy.knowledge.insight import session_recap
from therapy.knowledge.user_model import (
    SessionLeaseRevokedError,
    UserModel,
    boundary_matches,
)
from therapy.memory.lease import SessionStanding
from therapy.memory.store import MemoryStore
from therapy.memory.summarizer import entitle, make_summarizer
from therapy.observability import clock
from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import broad_span, run_in_thread
from therapy.voice import floor, live

logger = logging.getLogger(__name__)

type SessionTurns = Sequence[Mapping[str, object]]
type SummaryGenerator = Callable[[SessionTurns], Awaitable[str]]
type DistillationGenerator = Callable[
    [UserModel, SessionTurns, str], Awaitable[knowledge_distill.DistillResult]
]
type TextArtifactGenerator = Callable[[SessionTurns], Awaitable[str | None]]
#: What a finalization on main's word writes through, built off the loop.
type FinalizerStores = Callable[[], Awaitable[tuple[MemoryStore, UserModel]]]

#: Each session's pending finalizers, by the slot (lease token) that scheduled
#: each: a second pipeline of a session never hides the first one's (C2 §6.2).
_finalizers: dict[str, dict[object, asyncio.Task[None]]] = {}

#: Polling interval for checking owner-waiting status during finalization.
_YIELD_POLL_S = 0.1

#: Max time finalization defers to a live pipeline before proceeding.
_LONGEST_TO_STAND_ASIDE_S = 300.0

#: How long cancelled housekeeping gets to stop. Its writes are fenced, so this
#: wait is tidiness and not correctness, and it must not outlast a journal
#: acknowledgement that never comes (`summarizer._dispatch`).
_WORK_DRAIN_S = 2.0

#: How a finalization main granted ended, as `finalize_done` tells it (C2 §6.3).
FINALIZE_FINISHED: Final = "finished"
#: Its lease moved: nothing of it landed, and it did not go on under the new one.
FINALIZE_LEASE_REVOKED: Final = "lease_revoked"
FINALIZE_CANCELLED: Final = "cancelled"
FINALIZE_FAILED: Final = "failed"


def reconnect_grace_secs() -> float:
    """Return bounded time for a reconnect to cancel queued finalization."""
    raw = os.environ.get("THERAPY_RECONNECT_GRACE_SECS", "5")
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid reconnect grace configuration; using 5 seconds")
        return 5.0
    if math.isfinite(value) and 0 <= value <= 30:
        return value
    logger.warning("Reconnect grace must be between 0 and 30 seconds; using 5 seconds")
    return 5.0


type ArtifactOutcome = Literal[
    "succeeded", "failed", "deferred", "suppressed", "skipped", "lease_revoked"
]


@dataclass(frozen=True, slots=True)
class _SessionArtifacts:
    summary: str | None
    distillation: knowledge_distill.DistillResult
    recap: str | None
    title: str | None
    summary_outcome: ArtifactOutcome = "succeeded"
    distill_outcome: ArtifactOutcome = "succeeded"
    recap_outcome: ArtifactOutcome = "succeeded"
    title_outcome: ArtifactOutcome = "succeeded"


async def _default_summary(turns: SessionTurns) -> str:
    return await make_summarizer().summarize(turns)


async def _default_distillation(
    model: UserModel, turns: SessionTurns, session_id: str
) -> knowledge_distill.DistillResult:
    return await knowledge_distill.distill_session(model, turns, session_id)


def _distillation_under(lease_g: int) -> DistillationGenerator:
    """The default distillation, applied only under a finalizer's lease (C2 LD20)."""

    async def distill(
        model: UserModel, turns: SessionTurns, session_id: str
    ) -> knowledge_distill.DistillResult:
        return await knowledge_distill.distill_session(
            model, turns, session_id, lease_g=lease_g
        )

    return distill


def _read_outcome[T](stopped: asyncio.Future[T]) -> None:
    if not stopped.cancelled():
        stopped.exception()


async def _cancel_and_drain[T](work: asyncio.Future[T]) -> None:
    """Cancel `work` and give it `_WORK_DRAIN_S` to stop."""
    work.cancel()
    work.add_done_callback(_read_outcome)
    _, stalled = await asyncio.wait({work}, timeout=_WORK_DRAIN_S)
    if stalled:
        emit_event(
            "finalizer.work_outlived_cancellation",
            severity=logging.ERROR,
            component="voice",
            operation="finalize",
            outcome="timeout",
        )


async def _once_nobody_is_waiting[T](run: Callable[[], Awaitable[T]]) -> T:
    """Run one piece of housekeeping, but never while the owner is waiting.

    Asking before starting is not enough on its own. A distillation holds the
    model for the better part of a minute, so a sentence spoken a second after
    one begins would still sit through the rest of it. It has to be given up
    part-way and started again afterwards — this is background work, and doing
    it twice costs nobody anything they can feel, while making the owner wait
    once costs them the thing this whole app is for.
    """
    standing_aside_since = clock.now()

    def still_deferring() -> bool:
        """Whether to keep giving way, or to finally take a turn regardless."""
        if clock.now() - standing_aside_since >= _LONGEST_TO_STAND_ASIDE_S:
            return False
        return floor.owner_is_waiting()

    while True:
        if still_deferring():
            _note_giving_way("before_start")
        while still_deferring():
            await asyncio.sleep(_YIELD_POLL_S)
        work = asyncio.ensure_future(run())
        try:
            while True:
                done, _ = await asyncio.wait({work}, timeout=_YIELD_POLL_S)
                if done:
                    return work.result()
                if still_deferring():
                    _note_giving_way("mid_call")
                    await _cancel_and_drain(work)
                    if work.done() and not work.cancelled():
                        work.result()
                    break
        except asyncio.CancelledError:
            # `asyncio.wait` leaves the child running; a finalizer cancelled
            # here must not leave work behind to come back and write (C2 LD20).
            await _cancel_and_drain(work)
            raise


def _note_giving_way(when: str) -> None:
    """Housekeeping stood aside for the owner: whose floor it read is the process's."""
    emit_event(
        "finalizer.gave_way",
        component="voice",
        operation="finalize",
        outcome=when,
    )


def _held_by_nobody(session_id: str) -> bool:
    del session_id
    return False


async def finish_what_the_last_run_left(
    store: MemoryStore,
    *,
    user_model: UserModel,
    test_mode: bool = False,
    is_hosted: Callable[[str], bool] = _held_by_nobody,
    is_scheduled: Callable[[str], bool] = _held_by_nobody,
) -> list[str]:
    """Finalize the sessions a previous run was interrupted in the middle of.

    Standing aside is a promise to come back, and until now that promise only
    held for as long as the process did. Housekeeping deferred to the owner is
    deferred in memory: close the app while a summary is waiting its turn, or
    lose the process, and the conversation is left with no summary, no recap
    and no title, and nothing anywhere that remembers it is owed them.

    `end_session` is the last step of finalization, so a session with turns and
    no `ended_at` is exactly that debt, written down durably by the ordering
    rather than by a queue of its own. Repaying it needs no record of what was
    deferred: finalization is idempotent from the top, and redoing work that
    nobody read costs nobody anything they can feel.

    Ownership is taken the same way a live pipeline takes it, so a session that
    a reconnect has resumed is left to the pipeline that resumed it rather than
    being finalized underneath it: `is_hosted` is who can say, since that pipeline
    runs in a worker (C2 LD15), and `is_scheduled` for a session that ended since
    this boot began, whose closing is main's timer's. Each one goes through the
    usual gates, which is the point of doing this here rather than at startup
    directly: catching up on yesterday's paperwork must not be the thing that makes
    today's first sentence wait.

    Each session runs as a registered task, so that a commit can cancel the one it
    takes and no other (§6.3). The check here and the one in each pass leave the
    span of a pass, which that cancel and the lease fence cover.
    """
    waiting = await run_in_thread(
        WorkloadClass.BACKGROUND, store.sessions_awaiting_finalization
    )
    retriable = await run_in_thread(
        WorkloadClass.BACKGROUND, store.sessions_needing_artifact_retry
    )
    pending_sessions = list(dict.fromkeys([*waiting, *retriable]))
    finished: list[str] = []
    for session_id in pending_sessions:
        if (
            is_hosted(session_id)
            or is_scheduled(session_id)
            or session_finalizing(session_id)
        ):
            continue
        owner = live.claim(session_id)
        task = register_session_finalizer(
            session_id,
            owner,
            _finalize_data(
                session_id,
                store=store,
                user_model=user_model,
                owner=owner,
                test_mode=test_mode,
                is_hosted=is_hosted,
            ),
        )
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            await _cancel_and_drain(task)
            raise
        if task.cancelled():
            continue
        failure = task.exception()
        if failure is None:
            finished.append(session_id)
        else:  # one bad session must not strand the rest
            emit_event(
                "finalizer.catch_up_failed",
                severity=logging.WARNING,
                component="voice",
                operation="session",
                outcome="error",
                error_type=type(failure).__name__,
            )
    if finished:
        emit_event(
            "finalizer.caught_up",
            component="voice",
            operation="session",
            outcome="success",
            count=len(finished),
        )
    return finished


async def generate_session_artifacts(
    turns: SessionTurns,
    model: UserModel,
    session_id: str,
    *,
    summarize: SummaryGenerator = _default_summary,
    distill: DistillationGenerator = _default_distillation,
    recap: TextArtifactGenerator = session_recap,
    title: TextArtifactGenerator = entitle,
    skip_artifacts: frozenset[str] = frozenset(),
) -> _SessionArtifacts:
    """Generate independent finalization artifacts without failure coupling."""

    def artifact_outcome(artifact: str, outcome: str) -> None:
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_session_finalizations_total",
            1,
            {"artifact": artifact, "outcome": outcome},
        )

    def artifact_failed(artifact: str, exc: Exception) -> None:
        artifact_outcome(artifact, "error")
        emit_event(
            "finalizer.artifact_failed",
            severity=logging.WARNING,
            component="voice",
            operation=artifact,
            outcome="error",
            error_type=type(exc).__name__,
        )

    has_user_turns = any(turn.get("role") == "user" for turn in turns)
    from therapy import extensions as core_extensions
    from therapy.knowledge.crisis import (
        CrisisSeverity,
        active_account_id,
        assess_conversation_arc,
        session_has_tier2_crisis,
    )

    cur_account = active_account_id(model.data_dir)
    if core_extensions.advanced_crisis_active(cur_account):
        crisis_arc: CrisisSeverity = (
            "heavy_crisis" if session_has_tier2_crisis(cur_account, session_id) else "none"
        )
    else:
        crisis_arc = assess_conversation_arc(turns)
        if crisis_arc != "none":
            model.record_crisis_arc(session_id, crisis_arc, source="core_arc")

    def live_eligible_turns() -> list[Mapping[str, object]]:
        patterns = model.never_store_topics()
        if not patterns:
            return list(turns)
        return [
            turn
            for turn in turns
            if not any(
                boundary_matches(pattern, str(turn.get("text") or ""))
                for pattern in patterns
            )
        ]

    summary_value: str | None = None
    distilled = knowledge_distill.DistillResult(run_id="not-run")
    recap_value: str | None = None
    title_value: str | None = None
    summary_outcome: ArtifactOutcome = "skipped"
    distill_outcome: ArtifactOutcome = "skipped"
    recap_outcome: ArtifactOutcome = "skipped"
    title_outcome: ArtifactOutcome = "skipped"

    # Re-filter turns against live never_store boundaries INSIDE each admitted
    # `_once_nobody_is_waiting` invocation so a policy added while waiting for a
    # foreground turn to release the floor still fences the model call.
    stage_suppressed = object()

    if "summary" not in skip_artifacts:
        pre_summary_turns = live_eligible_turns()
        if has_user_turns and not any(
            turn.get("role") == "user" for turn in pre_summary_turns
        ):
            summary_outcome = "suppressed"
        else:
            async def _run_summary() -> object:
                stage_turns = live_eligible_turns()
                if has_user_turns and not any(
                    turn.get("role") == "user" for turn in stage_turns
                ):
                    return stage_suppressed
                return await summarize(stage_turns)

            try:
                with broad_span("voice.finalize", component="voice", operation="summary"):
                    raw_summary = await _once_nobody_is_waiting(_run_summary)
                if raw_summary is stage_suppressed:
                    summary_outcome = "suppressed"
                else:
                    candidate_summary = str(raw_summary).strip() or None
                    if candidate_summary and model.is_never_store(candidate_summary):
                        summary_outcome = "suppressed"
                    elif candidate_summary:
                        summary_value = candidate_summary
                        summary_outcome = "succeeded"
                    else:
                        summary_outcome = "skipped"
                    artifact_outcome("summary", "success")
            except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as exc:
                summary_outcome = "deferred"
                artifact_failed("summary", exc)
            except Exception as exc:
                summary_outcome = "failed"
                artifact_failed("summary", exc)

    if "distill" not in skip_artifacts:
        pre_distill_turns = live_eligible_turns()
        if has_user_turns and not any(
            turn.get("role") == "user" for turn in pre_distill_turns
        ):
            distill_outcome = "suppressed"
        else:
            async def _run_distill() -> object:
                stage_turns = live_eligible_turns()
                if has_user_turns and not any(
                    turn.get("role") == "user" for turn in stage_turns
                ):
                    return stage_suppressed
                return await distill(model, stage_turns, session_id)

            try:
                with broad_span("voice.finalize", component="voice", operation="distill"):
                    raw_distill = await _once_nobody_is_waiting(_run_distill)
                if raw_distill is stage_suppressed:
                    distill_outcome = "suppressed"
                else:
                    assert isinstance(raw_distill, knowledge_distill.DistillResult)
                    distilled = raw_distill
                    distill_outcome = "succeeded"
                    artifact_outcome("distill", "success")
            except SessionLeaseRevokedError:
                distill_outcome = "lease_revoked"
                artifact_outcome("distill", "lease_revoked")
            except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as exc:
                distill_outcome = "deferred"
                artifact_failed("distill", exc)
            except Exception as exc:
                distill_outcome = "failed"
                artifact_failed("distill", exc)

    if "recap" not in skip_artifacts:
        pre_recap_turns = live_eligible_turns()
        if has_user_turns and not any(
            turn.get("role") == "user" for turn in pre_recap_turns
        ):
            recap_outcome = "suppressed"
        else:
            async def _run_recap() -> object:
                stage_turns = live_eligible_turns()
                if has_user_turns and not any(
                    turn.get("role") == "user" for turn in stage_turns
                ):
                    return stage_suppressed
                return await recap(stage_turns)

            try:
                with broad_span("voice.finalize", component="voice", operation="recap"):
                    raw_recap = await _once_nobody_is_waiting(_run_recap)
                if raw_recap is stage_suppressed:
                    recap_outcome = "suppressed"
                else:
                    candidate_recap = (
                        str(raw_recap).strip() or None if raw_recap else None
                    )
                    if candidate_recap and model.is_never_store(candidate_recap):
                        recap_outcome = "suppressed"
                    elif candidate_recap:
                        recap_value = candidate_recap
                        recap_outcome = "succeeded"
                    else:
                        recap_outcome = "skipped"
                    artifact_outcome("recap", "success")
            except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as exc:
                recap_outcome = "deferred"
                artifact_failed("recap", exc)
            except Exception as exc:
                recap_outcome = "failed"
                artifact_failed("recap", exc)

    if "title" not in skip_artifacts:
        pre_title_turns = live_eligible_turns()
        if has_user_turns and not any(
            turn.get("role") == "user" for turn in pre_title_turns
        ):
            title_outcome = "suppressed"
        else:
            async def _run_title() -> object:
                stage_turns = live_eligible_turns()
                if has_user_turns and not any(
                    turn.get("role") == "user" for turn in stage_turns
                ):
                    return stage_suppressed
                if title is entitle and crisis_arc != "none":
                    return await entitle(stage_turns, force_gentle=True)
                return await title(stage_turns)

            try:
                with broad_span("voice.finalize", component="voice", operation="title"):
                    raw_title = await _once_nobody_is_waiting(_run_title)
                if raw_title is stage_suppressed:
                    title_outcome = "suppressed"
                else:
                    candidate_title = (
                        str(raw_title).strip() or None if raw_title else None
                    )
                    if candidate_title and model.is_never_store(candidate_title):
                        title_outcome = "suppressed"
                    elif candidate_title:
                        title_value = candidate_title
                        title_outcome = "succeeded"
                    else:
                        title_outcome = "skipped"
                    artifact_outcome("title", "success")
            except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as exc:
                title_outcome = "deferred"
                artifact_failed("title", exc)
            except Exception as exc:
                title_outcome = "failed"
                artifact_failed("title", exc)

    # Final fence against boundaries added while later stages ran.
    final_patterns = model.never_store_topics()
    if final_patterns:
        if summary_value and any(
            boundary_matches(p, summary_value) for p in final_patterns
        ):
            summary_value = None
            summary_outcome = "suppressed"
        if recap_value and any(
            boundary_matches(p, recap_value) for p in final_patterns
        ):
            recap_value = None
            recap_outcome = "suppressed"
        if title_value and any(
            boundary_matches(p, title_value) for p in final_patterns
        ):
            title_value = None
            title_outcome = "suppressed"
    return _SessionArtifacts(
        summary=summary_value,
        distillation=distilled,
        recap=recap_value,
        title=title_value,
        summary_outcome=summary_outcome,
        distill_outcome=distill_outcome,
        recap_outcome=recap_outcome,
        title_outcome=title_outcome,
    )


def _record_pending() -> None:
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_session_finalizers_pending",
        sum(len(tasks) for tasks in _finalizers.values()),
    )


def finalization_pending() -> bool:
    """Whether this process is finalizing any session."""
    return any(
        not task.done() for tasks in _finalizers.values() for task in tasks.values()
    )


def session_finalizing(session_id: str) -> bool:
    """Whether this process is finalizing `session_id` (§6.5)."""
    return any(not task.done() for task in _finalizers.get(session_id, {}).values())


async def _finalize_data(
    session_id: str,
    *,
    store: MemoryStore,
    user_model: UserModel,
    owner: object,
    test_mode: bool,
    is_hosted: Callable[[str], bool] = _held_by_nobody,
) -> None:
    """Close one owned session, starting over if a start that gave up revoked it.

    A start whose transaction lands and then gives up (C2 R17) leaves this owner
    the session under a lease it did not read, at any point of a pass, and nobody
    else will close it. A start that took the session leaves this one not the
    owner, so it stops; one still in flight may yet do either. Each pass after the
    first needs another start to have landed, so this cannot spin. What a pass
    repeats is safe to repeat: see `_finalize_under_one_lease`.
    """
    while await _finalize_under_one_lease(
        session_id,
        store=store,
        user_model=user_model,
        owner=owner,
        test_mode=test_mode,
        is_hosted=is_hosted,
    ):
        while live.standing_aside(session_id, owner):
            await asyncio.sleep(_YIELD_POLL_S)
        if not live.owns(session_id, owner):
            return


async def _finalize_under_one_lease(
    session_id: str,
    *,
    store: MemoryStore,
    user_model: UserModel,
    owner: object,
    test_mode: bool,
    is_hosted: Callable[[str], bool],
    granted_lease: int | None = None,
    account_id: str | None = None,
) -> bool:
    """Generate all artifacts and close the session; whether its lease refused that.

    Every write is made under the lease read here, before ownership is checked:
    a start that commits to the session after that check revokes it, and the
    writes still to come land nowhere (C2 LD20). Read after the check instead,
    it could be the committed start's own lease, or that of one still in flight.

    `live` is per process, so it cannot show a commit made in a worker (R23): for
    main, `is_hosted` does. It too is read after the lease: a slot exists from T1,
    so a lease a commit moved implies a hosted session, and this cannot miss it.

    Main's word carries the lease instead (`granted_lease`, R17): read with nothing
    of the session non-terminal, so it is exact.

    Repeating a refused pass doubles nothing. A refused write wrote nothing, and
    a distillation that did land is found by its run and not applied twice; a
    recap fills once, and a title only overwrites the one generated before.
    """
    from therapy.observability.telemetry import record_metric

    lease_g = (
        await run_in_thread(WorkloadClass.BACKGROUND, store.session_lease, session_id)
        if granted_lease is None
        else granted_lease
    )
    # A resume of the session is starting: wait to learn whether it takes the
    # session or fails and leaves it to this owner (C2 LD20).
    while live.standing_aside(session_id, owner):
        await asyncio.sleep(_YIELD_POLL_S)
    if not live.owns(session_id, owner) or is_hosted(session_id):
        record_metric(
            "therapy_session_finalizations_total",
            1,
            {"artifact": "session", "outcome": "ownership_skip"},
        )
        return False

    started = clock.now()
    turns = await run_in_thread(
        WorkloadClass.BACKGROUND, store.session_turns, session_id
    )
    if not any(turn.get("role") == "user" for turn in turns):
        deleted = await run_in_thread(
            WorkloadClass.BACKGROUND,
            store.delete_session_if_empty,
            session_id,
            lease_g=lease_g,
        )
        record_metric(
            "therapy_session_finalizations_total",
            1,
            {
                "artifact": "session",
                "outcome": "empty_deleted" if deleted else "intake_preserved",
            },
        )
        if deleted:
            emit_event(
                "voice.empty_session_discarded",
                component="voice",
                operation="finalize",
                outcome="success",
                count=len(turns),
            )
        return False
    summary: str | None = None
    title: str | None = None
    recap: str | None = None
    summary_outcome: ArtifactOutcome = "skipped"
    distill_outcome: ArtifactOutcome = "skipped"
    recap_outcome: ArtifactOutcome = "skipped"
    title_outcome: ArtifactOutcome = "skipped"
    # Drain any voice turns left `observation_state='pending'` by an off-path write
    # or detached retirement before inspecting `pending_observations` or distilling.
    observation_drain_failed = False
    try:
        await run_in_thread(
            WorkloadClass.BACKGROUND,
            partial(user_model.drain_pending_turn_observations, busy_timeout_ms=1500),
        )
    except Exception:
        observation_drain_failed = True
    existing_states = await run_in_thread(
        WorkloadClass.BACKGROUND, store.artifact_states, session_id
    )
    existing_session = await run_in_thread(
        WorkloadClass.BACKGROUND, store.session, session_id
    )
    skip_set: set[str] = {
        art
        for art, info in existing_states.items()
        if info.get("status") == "suppressed"
    }
    if existing_session is not None and existing_session.get("ended_at") is not None:
        if existing_session.get("summary") is not None:
            skip_set.add("summary")
        if existing_session.get("recap") is not None:
            skip_set.add("recap")
        if (
            existing_session.get("title") is not None
            and existing_states.get("title", {}).get("status") != "failed"
        ):
            skip_set.add("title")
        if existing_states.get("distill", {}).get("status") == "succeeded":
            pending = await run_in_thread(
                WorkloadClass.BACKGROUND,
                user_model.pending_observations,
                session_id,
                include_pending_sources=True,
            )
            if not any(row.get("source_turn_id") is not None for row in pending):
                skip_set.add("distill")
        # Never spend extra attempts on sibling artifacts that have already exhausted retries.
        for art, info in existing_states.items():
            raw_attempts = info.get("attempts")
            if (
                info.get("status") in {"failed", "pending_graduation"}
                and isinstance(raw_attempts, int)
                and raw_attempts >= 3
            ):
                if art == "distill":
                    ver = str(info.get("extractor_version") or "")
                    if ver and ver != knowledge_distill.EXTRACTOR_VERSION:
                        continue
                skip_set.add(art)
    defer_distill_for_pending = observation_drain_failed and "distill" not in skip_set
    if defer_distill_for_pending:
        skip_set.add("distill")
    skip_artifacts = frozenset(skip_set)
    if turns:
        if test_mode:
            from therapy.acceptance import ScriptedLLM

            scripted = ScriptedLLM()
            patterns = user_model.never_store_topics()
            eligible = [
                turn
                for turn in turns
                if not any(
                    boundary_matches(p, str(turn.get("text") or "")) for p in patterns
                )
            ]
            eligible_user = [
                turn for turn in eligible if turn.get("role") == "user"
            ]
            if not eligible_user:
                summary_outcome = "suppressed"
                distill_outcome = "suppressed"
                recap_outcome = "suppressed"
                title_outcome = "suppressed"
            else:
                last_user_text = str(eligible_user[-1]["text"])
                if "summary" not in skip_artifacts:
                    summary = f"The user said: {last_user_text}"
                    summary_outcome = "succeeded"
                if "distill" not in skip_artifacts:
                    try:
                        await knowledge_distill.distill_session(
                            user_model,
                            eligible,
                            session_id,
                            extractor=scripted.extract,
                            judger=scripted.judge,
                            extractor_version="pipecat-acceptance-v1",
                            lease_g=lease_g,
                        )
                        distill_outcome = "succeeded"
                    except SessionLeaseRevokedError:
                        _record_lease_revoked()
                        return True
                if "recap" not in skip_artifacts:
                    recap = f"You reflected on: {last_user_text}"
                    recap_outcome = "succeeded"
                if "title" not in skip_artifacts:
                    title = "Acceptance conversation"
                    title_outcome = "succeeded"
        else:
            from therapy.dialogue.dispatch import background_reply_source

            with background_reply_source(store.data_dir, session_id, account_id=account_id):
                if skip_artifacts:
                    artifacts = await generate_session_artifacts(
                        turns,
                        user_model,
                        session_id,
                        distill=_distillation_under(lease_g),
                        skip_artifacts=skip_artifacts,
                    )
                else:
                    artifacts = await generate_session_artifacts(
                        turns,
                        user_model,
                        session_id,
                        distill=_distillation_under(lease_g),
                    )
            summary = artifacts.summary
            recap = artifacts.recap
            title = artifacts.title
            summary_outcome = artifacts.summary_outcome
            distill_outcome = artifacts.distill_outcome
            recap_outcome = artifacts.recap_outcome
            title_outcome = artifacts.title_outcome
    if defer_distill_for_pending and distill_outcome == "skipped":
        distill_outcome = "failed"
    # Guarded, not merely truthy: a failed or junk generation must leave the
    # provisional title from the opening line standing. Blanking a working
    # title is strictly worse than never upgrading it, and `entitle` returns
    # None both when it fails and when the session is too thin to summarise.
    if title:
        await run_in_thread(
            WorkloadClass.BACKGROUND,
            store.set_auto_title,
            session_id,
            title,
            lease_g=lease_g,
        )
    if recap:
        await run_in_thread(
            WorkloadClass.BACKGROUND,
            store.ensure_recap,
            session_id,
            recap,
            lease_g=lease_g,
        )
    # Persist failed/suppressed artifact states under the lease BEFORE closing the
    # session so an interruption right after `end_session` never loses retry debt.
    pre_close_states = await run_in_thread(
        WorkloadClass.BACKGROUND, store.artifact_states, session_id
    )
    artifact_outcomes: tuple[
        tuple[Literal["summary", "recap", "title", "distill"], ArtifactOutcome], ...
    ] = (
        ("summary", summary_outcome),
        ("recap", recap_outcome),
        ("title", title_outcome),
        ("distill", distill_outcome),
    )
    for artifact_name, outcome in artifact_outcomes:
        if outcome not in {"failed", "deferred", "suppressed"}:
            continue
        current = pre_close_states.get(artifact_name, {}).get("status")
        if current == "suppressed" and outcome != "suppressed":
            continue
        if outcome in {"failed", "deferred"}:
            next_status: Literal[
                "succeeded", "failed", "suppressed", "pending_graduation"
            ] = (
                "pending_graduation"
                if artifact_name == "distill" and current == "pending_graduation"
                else "failed"
            )
            await run_in_thread(
                WorkloadClass.BACKGROUND,
                store.record_artifact_state,
                session_id,
                artifact_name,
                next_status,
                increment_attempts=(outcome == "failed"),
                extractor_version=knowledge_distill.EXTRACTOR_VERSION
                if artifact_name == "distill"
                else "",
                lease_g=lease_g,
            )
        else:
            await run_in_thread(
                WorkloadClass.BACKGROUND,
                store.record_artifact_state,
                session_id,
                artifact_name,
                "suppressed",
                extractor_version=knowledge_distill.EXTRACTOR_VERSION
                if artifact_name == "distill"
                else "",
                lease_g=lease_g,
            )
    closed = await run_in_thread(
        WorkloadClass.BACKGROUND,
        store.end_session,
        session_id,
        summary,
        lease_g=lease_g,
    )
    if not closed:
        _record_lease_revoked()
        return True
    # Record succeeded states after the lease-fenced close without clobbering any
    # 'suppressed' recorded during write fencing.
    latest_states = await run_in_thread(
        WorkloadClass.BACKGROUND, store.artifact_states, session_id
    )
    for artifact_name, outcome in artifact_outcomes:
        if outcome != "succeeded":
            continue
        current = latest_states.get(artifact_name, {}).get("status")
        if current == "suppressed":
            continue
        await run_in_thread(
            WorkloadClass.BACKGROUND,
            store.record_artifact_state,
            session_id,
            artifact_name,
            "succeeded",
            extractor_version=knowledge_distill.EXTRACTOR_VERSION
            if artifact_name == "distill"
            else "",
            lease_g=lease_g,
        )
    elapsed = clock.measure(started)
    if elapsed is None:
        # The clock went backwards across the finalization, so how long it took
        # is unknown. The session was still finalized, so the closing event
        # below still stands — only the duration is dropped.
        clock.record_clock_refusal()
    else:
        record_metric(
            "therapy_session_finalization_seconds",
            elapsed,
            {"outcome": "success"},
        )
    emit_event(
        "voice.session_closed",
        component="voice",
        operation="finalize",
        outcome="success",
        count=len(turns),
        session_id=session_id,
    )
    return False


def _record_lease_revoked() -> None:
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_session_finalizations_total",
        1,
        {"artifact": "session", "outcome": "lease_revoked"},
    )


async def finalize_owned_session(
    session_id: str,
    *,
    store: MemoryStore,
    user_model: UserModel,
    owner: object,
    test_mode: bool,
    parent_trace_id: str,
    parent_span_id: str,
    is_hosted: Callable[[str], bool] = _held_by_nobody,
) -> None:
    """Run finalization under a detached trace linked to its trigger."""
    from therapy.observability.telemetry import link_root

    with link_root(
        "session.finalize",
        component="voice",
        operation="finalize",
        parent_trace_id=parent_trace_id,
        parent_span_id=parent_span_id,
    ):
        await _finalize_data(
            session_id,
            store=store,
            user_model=user_model,
            owner=owner,
            test_mode=test_mode,
            is_hosted=is_hosted,
        )


def finalize_on_mains_word(
    session_id: str,
    *,
    lease_g: int,
    stores: FinalizerStores,
    test_mode: bool,
    done: Callable[[str], None],
    account_id: str | None = None,
) -> None:
    """Run the one pass main granted, under the lease it read; a worker's `finalize_start`.

    One pass, and never a second under a lease read here: a refused write means a
    commit landed somewhere, and in another worker neither `live` nor anything else
    in this process can say so. A retry would read that commit's lease and close a
    live conversation (R23). So the retry is main's, which knows who holds the session
    (`done`). The claim is taken here because a pipeline holds nothing past its end.
    """
    from therapy.observability.context import current_trace_context
    from therapy.observability.telemetry import link_root

    owner = live.claim(session_id)
    parent = current_trace_context()
    refused: list[bool] = []

    async def one_pass() -> None:
        store, user_model = await stores()
        with link_root(
            "session.finalize",
            component="voice",
            operation="finalize",
            parent_trace_id=parent.trace_id,
            parent_span_id=parent.span_id,
        ):
            refused.append(
                await _finalize_under_one_lease(
                    session_id,
                    store=store,
                    user_model=user_model,
                    owner=owner,
                    test_mode=test_mode,
                    is_hosted=_held_by_nobody,
                    granted_lease=lease_g,
                    account_id=account_id,
                )
            )

    def ended(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            done(FINALIZE_CANCELLED)
        elif task.exception() is not None:
            done(FINALIZE_FAILED)
        else:
            done(FINALIZE_LEASE_REVOKED if refused[0] else FINALIZE_FINISHED)

    register_session_finalizer(session_id, owner, one_pass()).add_done_callback(ended)


class FinalizesHere:
    """`FinalizerHome` for main: what its schedule does in this process (C2 §6.3)."""

    def __init__(
        self,
        store: MemoryStore,
        user_model: Callable[[], UserModel],
        *,
        is_hosted: Callable[[str], bool],
        test_mode: bool,
    ) -> None:
        self._store = store
        self._user_model = user_model
        self._is_hosted = is_hosted
        self._test_mode = test_mode

    def session_standing(self, session_id: str) -> SessionStanding:
        """The store's lease and open-ness now (R17, C2 §6.3); blocking."""
        return self._store.session_standing(session_id)

    def start(self, session_id: str, done: Callable[[], None]) -> None:
        """Finalize here as catch-up does, when no worker can (§6.3)."""
        from therapy.observability.context import current_trace_context

        owner = live.claim(session_id)
        parent = current_trace_context()
        task = register_session_finalizer(
            session_id,
            owner,
            finalize_owned_session(
                session_id,
                store=self._store,
                user_model=self._user_model(),
                owner=owner,
                test_mode=self._test_mode,
                parent_trace_id=parent.trace_id,
                parent_span_id=parent.span_id,
                is_hosted=self._is_hosted,
            ),
        )
        task.add_done_callback(lambda _: done())

    def cancel(self, session_id: str) -> bool:
        """A commit took this session: main's own finalization of it stops."""
        return cancel_session_finalizer(session_id)


def register_session_finalizer(
    session_id: str,
    owner: object,
    coroutine: Coroutine[object, object, None],
) -> asyncio.Task[None]:
    """Register one finalizer, cancelled by a resume's commit, drained at shutdown."""
    task = asyncio.create_task(coroutine, name=f"therapy-finalize-{session_id[:8]}")
    _finalizers.setdefault(session_id, {})[owner] = task
    _record_pending()

    def forget(done: asyncio.Task[None]) -> None:
        from therapy.observability.telemetry import record_metric

        cancelled = False
        try:
            failure = done.exception()
        except asyncio.CancelledError:
            failure = None
            cancelled = True
        if cancelled:
            record_metric(
                "therapy_session_finalizations_total",
                1,
                {"artifact": "session", "outcome": "cancelled"},
            )
        if failure is not None:
            logger.error(
                "Session finalizer failed",
                exc_info=(type(failure), failure, failure.__traceback__),
            )
            emit_event(
                "finalizer.failed",
                severity=logging.ERROR,
                component="voice",
                operation="finalize",
                outcome="error",
                error_type=type(failure).__name__,
            )
        live.release(session_id, owner)
        tasks = _finalizers.get(session_id)
        if tasks is not None and tasks.get(owner) is done:
            del tasks[owner]
            if not tasks:
                del _finalizers[session_id]
        _record_pending()

    task.add_done_callback(forget)
    return task


def cancel_session_finalizer(session_id: str) -> bool:
    """Cancel every finalization of a session a start has committed to.

    On main's word (`finalize_revoke`, R6), or by main for its own; never when the
    start begins (C2 G8): a resume that fails before committing leaves the owner's
    finalization as it was. A task cancelled inside a store write does not stop
    that write; the lease the same commit bumped fences it (LD20). Each one's live
    entry goes now, not when its task gets round to ending, so the commit is the
    only claim left. The committing start has none of its own to lose: until its
    commit's outcome is known it starts no finalization.
    """
    tasks = _finalizers.pop(session_id, None)
    if not tasks:
        return False
    for owner, task in tasks.items():
        task.cancel()
        live.release(session_id, owner)
    _record_pending()
    return True


def cancel_every_session_finalizer() -> int:
    """Cancel every finalization this process runs: whoever granted them is gone.

    A worker's, when main's stream ends (C2 §3, Restart). Each session stays open,
    so main's next boot finds it owed. One cancelled inside a store write does not
    stop that write; nothing after it in that pass is written. How many it cancelled.
    """
    sessions = tuple(_finalizers)
    return sum(cancel_session_finalizer(session_id) for session_id in sessions)


def schedule_idle_session_finalization(
    session_id: str,
    *,
    is_hosted: Callable[[str], bool],
    is_scheduled: Callable[[str], bool] = _held_by_nobody,
    data_dir: Path | None = None,
) -> str:
    """Queue full finalization for a known session no worker holds (C2 LD15)."""
    store = MemoryStore(data_dir)
    session = next(
        (item for item in store.sessions() if item["id"] == session_id),
        None,
    )
    if session is None:
        raise KeyError(session_id)
    if session["ended_at"] is not None:
        return "finalized"
    if session_finalizing(session_id) or is_scheduled(session_id):
        return "finalizing"
    if is_hosted(session_id):
        raise RuntimeError("Session is live")

    from therapy.observability.context import current_trace_context

    owner = live.claim(session_id)
    parent = current_trace_context()
    register_session_finalizer(
        session_id,
        owner,
        finalize_owned_session(
            session_id,
            store=store,
            user_model=UserModel(data_dir),
            owner=owner,
            test_mode=os.environ.get("THERAPY_TEST_MODE") == "1",
            parent_trace_id=parent.trace_id,
            parent_span_id=parent.span_id,
            is_hosted=is_hosted,
        ),
    )
    return "finalizing"


async def settle_closed_session_finalizer(session_id: str, timeout: float = 2.0) -> None:
    """Wait boundedly for a finalizer whose store write already closed `session_id`."""
    tasks = tuple(
        task for task in _finalizers.get(session_id, {}).values() if not task.done()
    )
    if not tasks:
        return
    await asyncio.wait(tasks, timeout=timeout)
    await asyncio.sleep(0)


async def drain_session_finalizers(timeout: float) -> None:
    """Wait boundedly for all session-finalization writes to finish."""
    tasks = tuple(task for pending in _finalizers.values() for task in pending.values())
    if not tasks:
        return
    _, pending = await asyncio.wait(tasks, timeout=timeout)
    if pending:
        emit_event(
            "finalizer.drain_timeout",
            severity=logging.ERROR,
            component="voice",
            operation="finalize",
            outcome="timeout",
            count=len(pending),
        )
        raise TimeoutError("Session finalization did not finish in time")
    await asyncio.sleep(0)
