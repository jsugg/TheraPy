"""Request-local policy resolved at the provider boundary."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

from therapy import extensions
from therapy.extensions import (
    ProviderIdentity,
    ReplyDraft,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    ReplyQualification,
    WorkerPolicy,
)
from therapy.observability.capture_policy import capture_scope


class ProviderNotAdmitted(RuntimeError):
    """Policy declined the provider without exposing the underlying request."""


@dataclass(frozen=True, slots=True)
class ReplyDispatch:
    context: ReplyPolicyContext
    override: ReplyPolicyOverride
    hooks: tuple[WorkerPolicy, ...]


def resolve_reply_dispatch(context: ReplyPolicyContext) -> ReplyDispatch | None:
    selected: ReplyPolicyOverride | None = None
    hooks: list[WorkerPolicy] = []
    for hook in extensions.worker_policies():
        if hook.reply_policy is not None:
            override = hook.reply_policy(context)
            if override is None:
                continue
            if selected is not None:
                raise ProviderNotAdmitted("Multiple reply overrides apply")
            selected = override
        elif hook.qualify_reply is None and hook.admit_provider is None:
            continue
        hooks.append(hook)
    return ReplyDispatch(context, selected or ReplyPolicyOverride(), tuple(hooks)) if hooks else None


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


_REPLY_FALLBACKS = {
    "en": "I'm here with you. Can you tell me what you need most right now?",
    "es": "Sigo aquí contigo. ¿Qué es lo que más necesitas ahora?",
    "pt": "Continuo aqui com você. Do que você mais precisa agora?",
}


def reply_fallback(language: str, dispatch: ReplyDispatch | None = None) -> str:
    if dispatch is not None and dispatch.override.fallback_reply:
        return dispatch.override.fallback_reply
    return _REPLY_FALLBACKS.get(language, _REPLY_FALLBACKS["en"])


@dataclass(frozen=True, slots=True)
class QualifiedReply:
    text: str
    safety_action: bool = False


async def qualified_reply(
    dispatch: ReplyDispatch,
    generate: Callable[[ReplyDispatch], Awaitable[str]],
    refresh: Callable[[], ReplyDispatch | None | Awaitable[ReplyDispatch | None]],
    *,
    deadline: float,
) -> str:
    return (await qualified_reply_outcome(dispatch, generate, refresh, deadline=deadline)).text


async def qualified_reply_outcome(
    dispatch: ReplyDispatch,
    generate: Callable[[ReplyDispatch], Awaitable[str]],
    refresh: Callable[[], ReplyDispatch | None | Awaitable[ReplyDispatch | None]],
    *,
    deadline: float,
) -> QualifiedReply:
    """Stage a draft privately and retry once while the original claim is held."""
    safety_action = dispatch.override.safety_action
    try:
        async with asyncio.timeout_at(deadline):
            for attempt in (1, 2):
                attempt_token = uuid.uuid4().hex
                with reply_dispatch_scope(dispatch):
                    draft = await generate(dispatch)
                result = await qualify_reply(dispatch, draft, attempt_token, attempt)
                refreshed = refresh()
                if isinstance(refreshed, Awaitable):
                    refreshed = await refreshed
                if refreshed is None:
                    return QualifiedReply(reply_fallback(dispatch.context.locale), safety_action)
                if refreshed.context == dispatch.context and refreshed.override == dispatch.override:
                    if result.approved:
                        return QualifiedReply(draft, safety_action or result.safety_action)
                    if result.replacement and result.replacement.strip():
                        return QualifiedReply(result.replacement, safety_action or result.safety_action)
                dispatch = refreshed
                safety_action |= dispatch.override.safety_action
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


_background_source: ContextVar[tuple[str, str | None] | None] = ContextVar(
    "background_reply_source", default=None,
)


@contextmanager
def background_reply_source(data_dir: Path, session_id: str | None) -> Generator[None]:
    if not any(hook.background_capture_policy is not None for hook in extensions.worker_policies()):
        yield
        return
    from therapy.lifecycle import account_for_root

    token = _background_source.set((account_for_root(data_dir), session_id))
    try:
        yield
    finally:
        _background_source.reset(token)


def resolve_background_dispatch(
    account_id: str | None, session_id: str | None,
) -> ReplyDispatch | None:
    from therapy.accounts.scope import current_account
    from therapy.voice.fence import session_owner

    hooks = extensions.worker_policies()
    if not any(hook.background_capture_policy is not None for hook in hooks):
        return None
    source = _background_source.get()
    account = current_account.get()
    if source is not None:
        owner, session_id = source
    else:
        owner = account_id or (account.account_id if account else session_owner().account_id)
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
