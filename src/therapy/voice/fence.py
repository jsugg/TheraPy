"""Whether the voice session doing the work is still the one being listened to.

Cancellation cannot be forced on work parked in a worker thread: a whisper
decode holds its thread until it returns, and `CancelledError` arrives only
afterwards. A superseded pipeline therefore keeps running for a while after the
connection it belonged to is gone, and until it notices it is perfectly capable
of persisting a turn, pushing audio, or stamping a landmark — into the session
that replaced it.

Refusing the replacement until the old one finished was how that used to be
avoided, but that charges a person's reconnect for the previous conversation's
teardown, which is the defect the spec's fix #4 names. Overlap is allowed now,
so the stragglers have to be fenced out instead: a superseded session may
finish, but its side effects must land nowhere.

The fence is a context variable rather than an argument because the work that
has to check it is spread across processors that never see the gateway, and
`asyncio.create_task` copies the context at creation — so a pipeline task, and
every task it spawns, inherits the fence of the session it belongs to without
anything having to thread it through.

Whose conversation the work is for travels the same way, beside the fence: the
inference client stamps every request with it, so the shared service can key
what it holds per conversation and later per account (owner ruling 2026-11-04,
"multi-user").
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Final

#: The predicate answering "is the session this code belongs to still current?",
#: or None outside any session.
_FENCE: ContextVar[Callable[[], bool] | None] = ContextVar(
    "therapy_voice_session_fence", default=None
)

#: The one account this server serves today. Multi-account support keys every
#: registry and inference request by it later, without a redesign.
DEFAULT_ACCOUNT_ID: Final = "default"


@dataclass(frozen=True, slots=True)
class SessionOwner:
    """Whose conversation the caller's work belongs to.

    `session_id` is None outside any conversation, and for a fresh one until its
    pipeline has resolved the id the conversation is stored under.
    """

    account_id: str = DEFAULT_ACCOUNT_ID
    session_id: str | None = None


#: Whose conversation the caller's work is for, or None when nobody has said.
_OWNER: ContextVar[SessionOwner | None] = ContextVar(
    "therapy_voice_session_owner", default=None
)


def session_is_live() -> bool:
    """Say whether the caller's voice session is still the current one."""
    fence = _FENCE.get()
    if fence is None:
        return True
    try:
        return fence()
    except Exception:
        # A fence that cannot answer must not take the session down with it.
        # Failing open keeps a broken predicate from silently discarding a live
        # person's turn; the opposite failure only lets a straggler through.
        return True


@contextmanager
def fenced_session(is_live: Callable[[], bool]) -> Generator[None]:
    """Mark everything started inside this block as belonging to one session."""
    token: Token[Callable[[], bool] | None] = _FENCE.set(is_live)
    try:
        yield
    finally:
        _FENCE.reset(token)


def session_owner() -> SessionOwner:
    """Say whose conversation the caller's work is for.

    When nobody has named one, the default account's, with no session.
    """
    owner = _OWNER.get()
    return SessionOwner() if owner is None else owner


def own_session(session_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID) -> None:
    """Name the conversation the calling task, and every task it starts, serves.

    Set rather than scoped: called from a conversation's own pipeline task, it
    lands in that task's copy of the context, which ends with the conversation.
    """
    _OWNER.set(SessionOwner(account_id, session_id))
