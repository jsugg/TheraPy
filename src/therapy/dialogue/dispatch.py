"""Request-local policy resolved at the provider boundary."""

from __future__ import annotations

import asyncio
import inspect
import os
import uuid
from collections.abc import Awaitable, Callable, Collection, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol, cast

from therapy import extensions
from therapy.extensions import (
    EgressGateMode,
    InferenceRouteUnavailable,
    ProviderIdentity,
    ProviderQuotaOrAuthError,
    ReplyDraft,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    ReplyQualification,
    WorkerPolicy,
)
from therapy.inference_routing import canonical_account_id
from therapy.observability.capture_policy import capture_scope


class ProviderNotAdmitted(RuntimeError):
    """Policy declined the provider without exposing the underlying request."""


@dataclass(frozen=True, slots=True)
class ReplyDispatch:
    context: ReplyPolicyContext
    override: ReplyPolicyOverride
    hooks: tuple[WorkerPolicy, ...]


def has_prefix_qualification(hooks: Sequence[WorkerPolicy]) -> bool:
    """Return True when a prefix qualifier exists and covers every whole-reply qualifier."""
    has_prefix = any(hook.qualify_reply_prefix is not None for hook in hooks)
    missing_on_whole = any(
        hook.qualify_reply is not None and hook.qualify_reply_prefix is None
        for hook in hooks
    )
    return has_prefix and not missing_on_whole


def reply_qualifiers(dispatch: ReplyDispatch) -> tuple[object, ...]:
    """Return the ordered tuple of configured whole-reply verifier callables."""
    return tuple(
        hook.qualify_reply for hook in dispatch.hooks if hook.qualify_reply is not None
    )


def prefix_qualifiers(dispatch: ReplyDispatch) -> tuple[object, ...]:
    """Return the ordered tuple of configured prefix verifier callables."""
    return tuple(
        hook.qualify_reply_prefix
        for hook in dispatch.hooks
        if hook.qualify_reply_prefix is not None
    )


def draft_prefix_aborters(dispatch: ReplyDispatch) -> tuple[object, ...]:
    """Return the ordered tuple of configured draft-prefix abort callables."""
    return tuple(
        hook.abort_draft_prefix
        for hook in dispatch.hooks
        if hook.abort_draft_prefix is not None
    )


def record_draft_prefix_aborters(seen: list[object], dispatch: ReplyDispatch) -> None:
    """Record every individual draft-prefix aborter observed on ``dispatch``."""
    for aborter in draft_prefix_aborters(dispatch):
        if not any(existing is aborter or existing == aborter for existing in seen):
            seen.append(aborter)


def missing_draft_prefix_aborters(seen: Sequence[object], dispatch: ReplyDispatch) -> bool:
    """Return True when any previously observed aborter is absent from ``dispatch``."""
    if not seen:
        return False
    current = draft_prefix_aborters(dispatch)
    return any(
        not any(item is expected or item == expected for item in current)
        for expected in seen
    )


def dispatch_has_qualification_guard(dispatch: ReplyDispatch) -> bool:
    """Return True when a dispatch requests qualification or carries any verifier."""
    return bool(
        dispatch.override.requires_draft_qualification
        or reply_qualifiers(dispatch)
        or prefix_qualifiers(dispatch)
    )


def safety_takes_over(dispatch: ReplyDispatch | None) -> bool:
    """Whether the safety rules, rather than the companion's own judgement, shape this reply."""
    return dispatch is not None and (
        dispatch.override.safety_action
        or dispatch.override.elevated
        or dispatch.override.direct_reply is not None
        or dispatch.override.requires_draft_qualification
    )


def direct_reply_requires_qualification(
    dispatch: ReplyDispatch,
    prior_required_replies: Collection[str] = (),
    *,
    required: bool = False,
) -> bool:
    """Return True when a direct reply must be qualified before release."""
    candidate = dispatch.override.direct_reply
    if candidate is None:
        return False
    if required or dispatch.override.requires_draft_qualification:
        return True
    stripped = candidate.strip()
    return any(item.strip() == stripped for item in prior_required_replies)


def direct_reply_missing_qualifiers(
    dispatch: ReplyDispatch,
    prior_required_replies: Collection[str] = (),
    *,
    required: bool = False,
) -> bool:
    """Return True when a direct reply requires qualification but has zero verifiers."""
    if not direct_reply_requires_qualification(
        dispatch, prior_required_replies, required=required,
    ):
        return False
    return not reply_qualifiers(dispatch)


def resolve_reply_dispatch(context: ReplyPolicyContext) -> ReplyDispatch | None:
    selected: ReplyPolicyOverride | None = None
    selected_owner: WorkerPolicy | None = None
    hooks: list[WorkerPolicy] = []
    for hook in extensions.worker_policies():
        if hook.reply_policy is not None:
            override = hook.reply_policy(context)
            if override is None:
                continue
            if selected is not None:
                raise ProviderNotAdmitted("Multiple reply overrides apply")
            selected = override
            selected_owner = hook
        elif (
            hook.qualify_reply is None
            and hook.qualify_reply_prefix is None
            and hook.abort_draft_prefix is None
            and hook.admit_provider is None
        ):
            continue
        hooks.append(hook)
    if not hooks:
        return None
    override = (
        selected
        if selected is not None
        else ReplyPolicyOverride(requires_draft_qualification=False)
    )
    other_hooks = tuple(hook for hook in hooks if hook is not selected_owner)
    force_qualification = any(
        hook.qualify_reply is not None or hook.qualify_reply_prefix is not None
        for hook in other_hooks
    )
    all_hooks_agree = selected_owner is not None and not other_hooks
    requires_qualification = override.requires_draft_qualification or force_qualification
    speculation_permitted = (
        all_hooks_agree and override.direct_reply is None and not override.safety_action
    )
    allow_speculative_tts = override.allow_speculative_tts and speculation_permitted
    allow_s1 = override.allow_s1_speculative_tts if speculation_permitted else False
    allow_s2 = override.allow_s2_speculative_tts if speculation_permitted else False
    egress_gate_mode: EgressGateMode = override.egress_gate_mode if speculation_permitted else "whole"
    if (
        egress_gate_mode == "prefix_g2"
        and requires_qualification
        and not has_prefix_qualification(hooks)
    ):
        egress_gate_mode = "whole"
    if (
        requires_qualification != override.requires_draft_qualification
        or allow_speculative_tts != override.allow_speculative_tts
        or allow_s1 != override.allow_s1_speculative_tts
        or allow_s2 != override.allow_s2_speculative_tts
        or egress_gate_mode != override.egress_gate_mode
    ):
        override = replace(
            override,
            requires_draft_qualification=requires_qualification,
            allow_speculative_tts=allow_speculative_tts,
            allow_s1_speculative_tts=allow_s1,
            allow_s2_speculative_tts=allow_s2,
            egress_gate_mode=egress_gate_mode,
        )
    return ReplyDispatch(context, override, tuple(hooks))


active_reply_dispatch: ContextVar[ReplyDispatch | None] = ContextVar(
    "active_reply_dispatch", default=None,
)
active_admitted_provider: ContextVar[ProviderIdentity | None] = ContextVar(
    "active_admitted_provider", default=None,
)


@contextmanager
def reply_dispatch_scope(dispatch: ReplyDispatch | None) -> Generator[None]:
    token = active_reply_dispatch.set(dispatch)
    provider_token = active_admitted_provider.set(None)
    try:
        if dispatch is None:
            yield
        else:
            with capture_scope(dispatch.override.capture_policy, dispatch.override.policy_revision):
                yield
    finally:
        active_admitted_provider.reset(provider_token)
        active_reply_dispatch.reset(token)


def admit_provider(
    dispatch: ReplyDispatch | None,
    identity: ProviderIdentity | None,
    *,
    metadata_only_supported: bool,
) -> None:
    if dispatch is None:
        return
    override = dispatch.override
    if override.capture_policy.metadata_only and not metadata_only_supported:
        raise ProviderNotAdmitted("Provider capture policy is unsupported")
    admission_hooks = tuple(
        hook.admit_provider for hook in dispatch.hooks if hook.admit_provider is not None
    )
    if not admission_hooks and not override.capture_policy.metadata_only:
        return
    if (
        identity is None
        or not identity.endpoint
        or not identity.resolved_model_revision
        or not identity.retention_policy
        or not admission_hooks
        or not all(hook(dispatch.context, identity) for hook in admission_hooks)
    ):
        raise ProviderNotAdmitted("Provider admission denied")


async def qualify_reply(
    dispatch: ReplyDispatch, text: str, attempt_token: str, attempt: Literal[1, 2],
) -> ReplyQualification:
    if not text.strip():
        return ReplyQualification(False)
    if dispatch.override.requires_draft_qualification and not reply_qualifiers(dispatch):
        return ReplyQualification(False)
    draft = ReplyDraft(dispatch.context, text, attempt_token, attempt)
    safety_action = False
    with reply_dispatch_scope(dispatch):
        for hook in dispatch.hooks:
            if hook.qualify_reply is None:
                continue
            result = await hook.qualify_reply(draft)
            if isinstance(result, ReplyQualification):
                if not result.approved:
                    return result
                safety_action |= result.safety_action
            elif not result:
                return ReplyQualification(False)
    return ReplyQualification(True, safety_action=safety_action)


def abort_draft_prefix(dispatch: ReplyDispatch, prefix: str) -> bool:
    """Run synchronous, no-I/O draft-prefix abort predicates across hooks."""
    for hook in dispatch.hooks:
        if hook.abort_draft_prefix is None:
            continue
        if hook.abort_draft_prefix(dispatch.context, prefix):
            return True
    return False


async def qualify_reply_prefix(
    dispatch: ReplyDispatch, text: str, attempt_token: str, attempt: Literal[1, 2],
) -> ReplyQualification:
    if not text.strip():
        return ReplyQualification(False)
    if dispatch.override.requires_draft_qualification and not has_prefix_qualification(
        dispatch.hooks
    ):
        return ReplyQualification(False)
    draft = ReplyDraft(dispatch.context, text, attempt_token, attempt)
    safety_action = False
    with reply_dispatch_scope(dispatch):
        for hook in dispatch.hooks:
            if hook.qualify_reply_prefix is None:
                continue
            raw = hook.qualify_reply_prefix(draft)
            result = await raw if isinstance(raw, Awaitable) else raw
            if isinstance(result, ReplyQualification):
                if not result.approved:
                    return result
                safety_action |= result.safety_action
            elif not result:
                return ReplyQualification(False)
    return ReplyQualification(True, safety_action=safety_action)


_REPLY_FALLBACKS = {
    "en": "I'm here with you. Can you tell me what you need most right now?",
    "es": "Sigo aquí contigo. ¿Qué es lo que más necesitas ahora?",
    "pt": "Continuo aqui com você. Do que você mais precisa agora?",
}


_UNAVAILABLE_REPLIES = {
    "en": "I can't answer right now. Please try again in a little while.",
    "es": "No puedo responder ahora mismo. Inténtalo de nuevo en un momento.",
    "pt": "Não consigo responder agora. Tente novamente daqui a pouco.",
}


def unavailable_reply(language: str, dispatch: ReplyDispatch | None = None) -> str:
    if dispatch is not None and dispatch.override.fallback_reply is not None:
        return dispatch.override.fallback_reply
    return _UNAVAILABLE_REPLIES.get(language, _UNAVAILABLE_REPLIES["en"])


def reply_fallback(language: str, dispatch: ReplyDispatch | None = None) -> str:
    if dispatch is not None and dispatch.override.fallback_reply:
        return dispatch.override.fallback_reply
    return _REPLY_FALLBACKS.get(language, _REPLY_FALLBACKS["en"])


@dataclass(frozen=True, slots=True)
class QualifiedReply:
    text: str
    safety_action: bool = False


class _KeywordAttemptRefresh(Protocol):
    def __call__(
        self, *, attempt: Literal[1, 2],
    ) -> ReplyDispatch | None | Awaitable[ReplyDispatch | None]: ...


type ReplyDispatchRefresh = (
    Callable[[], ReplyDispatch | None | Awaitable[ReplyDispatch | None]]
    | Callable[[Literal[1, 2]], ReplyDispatch | None | Awaitable[ReplyDispatch | None]]
    | _KeywordAttemptRefresh
)


def refresh_accepts_attempt(
    refresh: Callable[..., object],
) -> Literal["none", "positional", "keyword"]:
    try:
        signature = inspect.signature(refresh)
    except (TypeError, ValueError):
        return "none"
    params = list(signature.parameters.values())
    if not params:
        return "none"
    for param in params:
        if param.name == "attempt" and param.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                return "positional"
            return "keyword"
    if any(
        param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        and param.default is inspect.Parameter.empty
        for param in params
    ):
        return "positional"
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params):
        return "keyword"
    if any(
        param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for param in params
    ):
        return "positional"
    return "none"


async def invoke_dispatch_refresh(
    refresh: ReplyDispatchRefresh, attempt: Literal[1, 2],
) -> ReplyDispatch | None:
    mode = refresh_accepts_attempt(refresh)
    raw_refresh = cast(
        Callable[..., ReplyDispatch | None | Awaitable[ReplyDispatch | None]], refresh
    )
    if mode == "keyword":
        refreshed = raw_refresh(attempt=attempt)
    elif mode == "positional":
        refreshed = raw_refresh(attempt)
    else:
        refreshed = raw_refresh()
    if isinstance(refreshed, Awaitable):
        return await refreshed
    return refreshed


async def qualified_reply(
    dispatch: ReplyDispatch,
    generate: Callable[[ReplyDispatch], Awaitable[str]],
    refresh: ReplyDispatchRefresh,
    *,
    deadline: float,
) -> str:
    return (await qualified_reply_outcome(dispatch, generate, refresh, deadline=deadline)).text


async def qualified_reply_outcome(
    dispatch: ReplyDispatch,
    generate: Callable[[ReplyDispatch], Awaitable[str]],
    refresh: ReplyDispatchRefresh,
    *,
    deadline: float,
) -> QualifiedReply:
    """Stage a draft privately and retry once while the original claim is held."""
    safety_action = dispatch.override.safety_action
    started_direct = dispatch.override.direct_reply is not None
    required_direct_replies: set[str] = set()
    turn_required_qualification = False
    seen_aborters: list[object] = []
    accepts_attempt = refresh_accepts_attempt(refresh) != "none"

    async def _fetch_refresh(target_attempt: Literal[1, 2]) -> ReplyDispatch | None:
        nonlocal turn_required_qualification
        updated = await invoke_dispatch_refresh(refresh, target_attempt)
        if updated is not None:
            if dispatch_has_qualification_guard(updated):
                turn_required_qualification = True
            record_draft_prefix_aborters(seen_aborters, updated)
        return updated
    try:
        async with asyncio.timeout_at(deadline):
            for attempt in (1, 2):
                safety_action |= dispatch.override.safety_action
                if dispatch_has_qualification_guard(dispatch):
                    turn_required_qualification = True
                record_draft_prefix_aborters(seen_aborters, dispatch)
                attempt_requires_qualification = attempt == 2 and turn_required_qualification
                attempt_token = uuid.uuid4().hex
                if started_direct and dispatch.override.direct_reply is None:
                    return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                if dispatch.override.direct_reply is not None:
                    candidate = dispatch.override.direct_reply
                    if not candidate.strip():
                        return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                    direct_required = direct_reply_requires_qualification(
                        dispatch, required_direct_replies, required=attempt_requires_qualification,
                    )
                    if direct_required and not reply_qualifiers(dispatch):
                        return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                    if missing_draft_prefix_aborters(seen_aborters, dispatch):
                        return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                    if abort_draft_prefix(dispatch, candidate):
                        if attempt == 2:
                            return QualifiedReply(
                                reply_fallback(dispatch.context.locale, dispatch), safety_action
                            )
                        refreshed = await _fetch_refresh(2)
                        if refreshed is None:
                            return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                        safety_action |= refreshed.override.safety_action
                        if (
                            direct_reply_missing_qualifiers(
                                refreshed,
                                required_direct_replies,
                                required=turn_required_qualification,
                            )
                            or missing_draft_prefix_aborters(seen_aborters, refreshed)
                            or refreshed.override.direct_reply is None
                        ):
                            return QualifiedReply(
                                reply_fallback(refreshed.context.locale, refreshed), safety_action
                            )
                        dispatch = refreshed
                        continue
                    if direct_required:
                        required_direct_replies.add(candidate)
                        turn_required_qualification = True
                        result = await qualify_reply(dispatch, candidate, attempt_token, attempt)
                        safety_action |= result.safety_action
                        if not result.approved:
                            turn_required_qualification = True
                    else:
                        result = ReplyQualification(True)
                    refreshed = await _fetch_refresh(attempt)
                    if refreshed is None:
                        return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                    safety_action |= refreshed.override.safety_action
                    refreshed_required = attempt_requires_qualification or direct_required
                    if direct_reply_missing_qualifiers(
                        refreshed, required_direct_replies, required=refreshed_required,
                    ):
                        return QualifiedReply(
                            reply_fallback(refreshed.context.locale, refreshed), safety_action
                        )
                    if missing_draft_prefix_aborters(seen_aborters, refreshed):
                        return QualifiedReply(
                            reply_fallback(refreshed.context.locale, refreshed), safety_action
                        )
                    if refreshed.context == dispatch.context and refreshed.override == dispatch.override:
                        qualifiers_stable = True
                        if draft_prefix_aborters(refreshed) != draft_prefix_aborters(
                            dispatch
                        ) and abort_draft_prefix(refreshed, candidate):
                            qualifiers_stable = False
                        if qualifiers_stable and direct_reply_requires_qualification(
                            refreshed, required_direct_replies, required=refreshed_required,
                        ) and (reply_qualifiers(refreshed) != reply_qualifiers(dispatch)):
                            result = await qualify_reply(refreshed, candidate, attempt_token, attempt)
                            safety_action |= result.safety_action
                            if not result.approved:
                                turn_required_qualification = True
                            if result.approved or bool(result.replacement and result.replacement.strip()):
                                rechecked = await _fetch_refresh(attempt)
                                if rechecked is None:
                                    return QualifiedReply(
                                        reply_fallback(dispatch.context.locale), safety_action
                                    )
                                safety_action |= rechecked.override.safety_action
                                if direct_reply_missing_qualifiers(
                                    rechecked, required_direct_replies, required=refreshed_required,
                                ):
                                    return QualifiedReply(
                                        reply_fallback(rechecked.context.locale, rechecked), safety_action
                                    )
                                if missing_draft_prefix_aborters(seen_aborters, rechecked):
                                    return QualifiedReply(
                                        reply_fallback(rechecked.context.locale, rechecked), safety_action
                                    )
                                if (
                                    rechecked.context != refreshed.context
                                    or rechecked.override != refreshed.override
                                    or reply_qualifiers(rechecked) != reply_qualifiers(refreshed)
                                    or draft_prefix_aborters(rechecked)
                                    != draft_prefix_aborters(refreshed)
                                ):
                                    qualifiers_stable = False
                                refreshed = rechecked
                        if qualifiers_stable:
                            if missing_draft_prefix_aborters(seen_aborters, refreshed):
                                return QualifiedReply(
                                    reply_fallback(refreshed.context.locale, refreshed),
                                    safety_action,
                                )
                            if result.approved:
                                if abort_draft_prefix(refreshed, candidate):
                                    if attempt == 2:
                                        return QualifiedReply(
                                            reply_fallback(refreshed.context.locale, refreshed),
                                            safety_action,
                                        )
                                else:
                                    return QualifiedReply(candidate, safety_action)
                            elif result.replacement and result.replacement.strip():
                                if abort_draft_prefix(refreshed, result.replacement):
                                    turn_required_qualification = True
                                    if attempt == 2:
                                        return QualifiedReply(
                                            reply_fallback(refreshed.context.locale, refreshed),
                                            safety_action,
                                        )
                                else:
                                    return QualifiedReply(result.replacement, safety_action)
                            else:
                                return QualifiedReply(
                                    reply_fallback(refreshed.context.locale, refreshed), safety_action
                                )
                    if refreshed.override.direct_reply is None:
                        return QualifiedReply(
                            reply_fallback(refreshed.context.locale, refreshed), safety_action
                        )
                    if attempt == 1 and accepts_attempt:
                        refreshed = await _fetch_refresh(2)
                        if refreshed is None:
                            return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                        safety_action |= refreshed.override.safety_action
                        if direct_reply_missing_qualifiers(
                            refreshed, required_direct_replies, required=turn_required_qualification,
                        ):
                            return QualifiedReply(
                                reply_fallback(refreshed.context.locale, refreshed), safety_action
                            )
                        if missing_draft_prefix_aborters(seen_aborters, refreshed):
                            return QualifiedReply(
                                reply_fallback(refreshed.context.locale, refreshed), safety_action
                            )
                        if refreshed.override.direct_reply is None:
                            return QualifiedReply(
                                reply_fallback(refreshed.context.locale, refreshed), safety_action
                            )
                    dispatch = refreshed
                    continue

                must_qualify = (
                    dispatch.override.requires_draft_qualification or attempt_requires_qualification
                )
                if (must_qualify or turn_required_qualification) and not reply_qualifiers(dispatch):
                    return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                if missing_draft_prefix_aborters(seen_aborters, dispatch):
                    return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                with reply_dispatch_scope(dispatch):
                    draft = await generate(dispatch)
                if draft.strip() and abort_draft_prefix(dispatch, draft):
                    if attempt == 2:
                        return QualifiedReply(
                            reply_fallback(dispatch.context.locale, dispatch), safety_action
                        )
                    refreshed = await _fetch_refresh(2)
                    if refreshed is None:
                        return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                    safety_action |= refreshed.override.safety_action
                    dispatch = refreshed
                    continue
                if (must_qualify or turn_required_qualification) and not reply_qualifiers(dispatch):
                    return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)
                if must_qualify:
                    result = await qualify_reply(dispatch, draft, attempt_token, attempt)
                    safety_action |= result.safety_action
                    if not result.approved:
                        turn_required_qualification = True
                else:
                    result = ReplyQualification(bool(draft.strip()))
                if result.approved and not extensions.advanced_crisis_active(
                    dispatch.context.account_id
                ):
                    from therapy.knowledge.crisis import check_reply_safety

                    if check_reply_safety(draft):
                        result = ReplyQualification(False, safety_action=result.safety_action)
                can_publish = result.approved or bool(result.replacement and result.replacement.strip())
                if can_publish:
                    refreshed = await _fetch_refresh(attempt)
                    if refreshed is None:
                        return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                    safety_action |= refreshed.override.safety_action
                    if missing_draft_prefix_aborters(seen_aborters, refreshed):
                        return QualifiedReply(
                            reply_fallback(refreshed.context.locale, refreshed),
                            safety_action,
                        )
                    if refreshed.context == dispatch.context and refreshed.override == dispatch.override:
                        qualifiers_stable = True
                        if (
                            refreshed.override.requires_draft_qualification
                            or attempt_requires_qualification
                            or turn_required_qualification
                        ) and not reply_qualifiers(refreshed):
                            return QualifiedReply(
                                reply_fallback(refreshed.context.locale, refreshed),
                                safety_action,
                            )
                        if draft_prefix_aborters(refreshed) != draft_prefix_aborters(
                            dispatch
                        ) and abort_draft_prefix(refreshed, draft):
                            qualifiers_stable = False
                        if qualifiers_stable and (
                            refreshed.override.requires_draft_qualification
                            or attempt_requires_qualification
                        ) and (reply_qualifiers(refreshed) != reply_qualifiers(dispatch)):
                            result = await qualify_reply(refreshed, draft, attempt_token, attempt)
                            safety_action |= result.safety_action
                            if not result.approved:
                                turn_required_qualification = True
                            can_publish = result.approved or bool(
                                result.replacement and result.replacement.strip()
                            )
                            if can_publish:
                                rechecked = await _fetch_refresh(attempt)
                                if rechecked is None:
                                    return QualifiedReply(
                                        reply_fallback(dispatch.context.locale), safety_action
                                    )
                                safety_action |= rechecked.override.safety_action
                                if (
                                    rechecked.override.requires_draft_qualification
                                    or attempt_requires_qualification
                                    or turn_required_qualification
                                ) and not reply_qualifiers(rechecked):
                                    return QualifiedReply(
                                        reply_fallback(rechecked.context.locale, rechecked), safety_action
                                    )
                                if missing_draft_prefix_aborters(seen_aborters, rechecked):
                                    return QualifiedReply(
                                        reply_fallback(rechecked.context.locale, rechecked), safety_action
                                    )
                                if (
                                    rechecked.context != refreshed.context
                                    or rechecked.override != refreshed.override
                                    or reply_qualifiers(rechecked) != reply_qualifiers(refreshed)
                                    or draft_prefix_aborters(rechecked)
                                    != draft_prefix_aborters(refreshed)
                                ):
                                    qualifiers_stable = False
                                refreshed = rechecked
                            else:
                                qualifiers_stable = False
                        if qualifiers_stable:
                            if missing_draft_prefix_aborters(seen_aborters, refreshed):
                                return QualifiedReply(
                                    reply_fallback(refreshed.context.locale, refreshed),
                                    safety_action,
                                )
                            if result.approved:
                                if abort_draft_prefix(refreshed, draft):
                                    if attempt == 2:
                                        return QualifiedReply(
                                            reply_fallback(refreshed.context.locale, refreshed),
                                            safety_action,
                                        )
                                else:
                                    return QualifiedReply(draft, safety_action)
                            elif result.replacement and result.replacement.strip():
                                if abort_draft_prefix(refreshed, result.replacement):
                                    turn_required_qualification = True
                                    if attempt == 2:
                                        return QualifiedReply(
                                            reply_fallback(refreshed.context.locale, refreshed),
                                            safety_action,
                                        )
                                else:
                                    return QualifiedReply(result.replacement, safety_action)
                    if attempt == 1 and accepts_attempt:
                        refreshed = await _fetch_refresh(2)
                        if refreshed is None:
                            return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                        safety_action |= refreshed.override.safety_action
                else:
                    safety_action |= result.safety_action
                    if must_qualify:
                        turn_required_qualification = True
                    refreshed = await _fetch_refresh(2)
                    if refreshed is None:
                        return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                dispatch = refreshed
                safety_action |= dispatch.override.safety_action
    except (InferenceRouteUnavailable, ProviderQuotaOrAuthError):
        return QualifiedReply(unavailable_reply(dispatch.context.locale, dispatch), safety_action)
    except Exception as exc:
        from therapy.memory.store import (
            AnswerMembershipConflict,
            StaleTranscriptGenerationError,
        )

        if isinstance(exc, (AnswerMembershipConflict, StaleTranscriptGenerationError)):
            raise
        # Provider and verifier failures can contain request data.
        pass
    return QualifiedReply(reply_fallback(dispatch.context.locale, dispatch), safety_action)


_background_source: ContextVar[tuple[str, str | None, Path] | None] = ContextVar(
    "background_reply_source", default=None,
)


@contextmanager
def background_reply_source(
    data_dir: Path, session_id: str | None, *, account_id: str | None = None,
) -> Generator[None]:
    if not any(
        hook.background_capture_policy is not None
        or hook.resolve_llm is not None
        or hook.advanced_crisis_active is not None
        or hook.recent_crisis_moments is not None
        for hook in extensions.worker_policies()
    ):
        yield
        return
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID

    previous = _background_source.get()
    inherited = previous[0] if previous is not None and previous[2] == data_dir else DEFAULT_ACCOUNT_ID
    token = _background_source.set((account_id or inherited, session_id, data_dir))
    try:
        yield
    finally:
        _background_source.reset(token)


def resolve_background_account_id(account_id: str | None) -> str:
    from therapy.accounts.scope import current_account
    from therapy.voice.fence import session_owner

    source = _background_source.get()
    account = current_account.get()
    source_id = source[0] if source else None
    owner = account_id or source_id or (account.account_id if account else session_owner().account_id)
    root = source[2] if source else (account.data_dir if account else None)
    root = root or Path(os.getenv("THERAPY_DATA_DIR", "data"))
    return canonical_account_id(owner, root)


def resolve_background_dispatch(
    account_id: str | None, session_id: str | None,
    *,
    canonical: bool = False,
) -> ReplyDispatch | None:
    hooks = extensions.worker_policies()
    if not any(hook.background_capture_policy is not None for hook in hooks):
        return None
    source = _background_source.get()
    if source is not None and session_id is None:
        session_id = source[1]
    owner = account_id if canonical and account_id is not None else resolve_background_account_id(account_id)
    protected = [
        policy
        for hook in hooks if hook.background_capture_policy is not None
        and (policy := hook.background_capture_policy(owner)).metadata_only
    ]
    if not protected:
        return None
    if len(protected) > 1:
        raise ProviderNotAdmitted("Multiple background capture policies apply")
    capture = protected[0]
    return ReplyDispatch(
        ReplyPolicyContext(owner, session_id or "", "", None, "standard", False),
        ReplyPolicyOverride(capture_policy=capture, policy_revision=capture.policy_revision),
        hooks,
    )
