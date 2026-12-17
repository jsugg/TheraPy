"""Lifecycle notifications scoped to the account whose data is changing."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from therapy import extensions
from therapy.extensions import AssistantTurnCommit, LifecycleOperation, UserTurnCommit
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, session_owner

if TYPE_CHECKING:
    from therapy.perception.stt import TranscriptQuality

_LOG = logging.getLogger(__name__)
_user_turn_decode: ContextVar[tuple[TranscriptQuality, str | None]] = ContextVar(
    "user_turn_decode", default=("unknown", None),
)


def account_for_root(data_dir: Path) -> str:
    """Use the same account identity in requests, workers and maintenance."""
    from therapy.accounts.catalog import catalog_for, root_account
    from therapy.accounts.scope import auth_required, current_account

    account = current_account.get()
    if account is not None and account.account_id != DEFAULT_ACCOUNT_ID:
        return account.account_id
    member = root_account(data_dir)
    if member is not None:
        return member
    if auth_required():
        return catalog_for(data_dir).owner_account() or DEFAULT_ACCOUNT_ID
    return session_owner().account_id


_lifecycle_notification_suppressed: ContextVar[bool] = ContextVar(
    "lifecycle_notification_suppressed", default=False,
)


@contextmanager
def suppress_lifecycle_notification() -> Generator[None]:
    token = _lifecycle_notification_suppressed.set(True)
    try:
        yield
    finally:
        _lifecycle_notification_suppressed.reset(token)


def lifecycle_enabled() -> bool:
    return not _lifecycle_notification_suppressed.get() and any(
        ext.before_lifecycle or ext.after_lifecycle for ext in extensions.get_extensions()
    )


def begin_operation(operation: LifecycleOperation) -> None:
    """Persist intent before the caller changes core state."""
    for extension in extensions.get_extensions():
        if extension.before_lifecycle is not None:
            extension.before_lifecycle(operation)


def complete_operation(operation: LifecycleOperation) -> None:
    """Publish a positive core outcome. Extensions may reconcile this after restart."""
    for extension in extensions.get_extensions():
        if extension.after_lifecycle is not None:
            extension.after_lifecycle(operation)


def pending_account_erases() -> frozenset[str]:
    return frozenset(
        account_id
        for extension in extensions.get_extensions()
        if extension.pending_account_erases is not None
        for account_id in extension.pending_account_erases()
    )


def account_erase_operation(account_id: str) -> LifecycleOperation:
    # Account IDs are never reused, so the parent and recovery name the same erase.
    return LifecycleOperation(f"account_erase:{account_id}", "account_erase", account_id)


@contextmanager
def user_turn_quality(quality: TranscriptQuality, recognizer: str | None = None) -> Generator[None, None, None]:
    token = _user_turn_decode.set((quality, recognizer))
    try:
        yield
    finally:
        _user_turn_decode.reset(token)


def wake_user_commit(data_dir: Path, session_id: str, turn_id: int, generation: str) -> None:
    """Best-effort wake. Canonical rows remain the polling source of truth."""
    for policy in extensions.worker_policies():
        if policy.on_user_turn_committed is not None:
            try:
                policy.on_user_turn_committed(
                    UserTurnCommit(account_for_root(data_dir), generation, session_id, turn_id, *_user_turn_decode.get())
                )
            except Exception as exc:
                _LOG.warning("Extension user-turn wake failed (%s)", type(exc).__name__)



def deliver_assistant_commit(commit: AssistantTurnCommit) -> None:
    """Deliver a durable assistant-turn commit to every policy; raise on failure."""
    first_error: Exception | None = None
    for policy in extensions.worker_policies():
        if policy.on_assistant_turn_committed is not None:
            try:
                policy.on_assistant_turn_committed(commit)
            except Exception as exc:
                _LOG.warning("Extension assistant-turn wake failed (%s)", type(exc).__name__)
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def wake_assistant_commit(commit: AssistantTurnCommit) -> None:
    try:
        deliver_assistant_commit(commit)
    except Exception:
        return
