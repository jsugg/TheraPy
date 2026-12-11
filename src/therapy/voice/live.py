"""Live-pipeline session ownership (framework-free runtime state).

A reconnect can resume a session while the previous pipeline's
finalization is still pending — ownership tokens make stale finalizers
no-ops, and let the review API refuse to delete a session a pipeline is
actively writing to.

Not single-threaded any more, and the lock is why. `mark_persisted` is
called from the same worker thread that does the durable write, because
the durable transition and the record of it must not be able to separate;
`claim` runs on the event loop. `mark_persisted` is a read-modify-write of
`_owners`, so without the lock a claim landing between its read and its
write is silently undone — the new pipeline loses ownership of a session
it is actively writing to, its finalizer becomes a no-op, and the review
API lets the session be deleted underneath it.

Keyed by slot (C2 §6.2): every pipeline start of a session holds an entry of
its own, and only one of them owns the session. A start `register`s an entry
that owns nothing; the owner moves only when a start `commit`s, which it does
once it has succeeded; a start that fails before that is `abandon`ed, leaving
every other entry, the owner's included, as it was. `claim` is register and
commit in one, for a claimant with no start to fail (finalization run outside
any pipeline).
"""

import threading
from dataclasses import dataclass
from typing import cast


@dataclass(slots=True)
class _MaterializationState:
    """Shared durable-transition state for one reconnect lineage."""

    persisted: bool = False


@dataclass(slots=True)
class _MaterializationCapability:
    """Single-use authority to persist one previously ephemeral session id."""

    session_id: str
    state: _MaterializationState
    consumed: bool = False


@dataclass(slots=True, eq=False)
class _OwnerToken:
    """Opaque owner identity retaining its materialization lineage."""

    materialization_state: _MaterializationState | None


@dataclass(frozen=True, slots=True)
class LeaseSnapshot:
    """Persona and authority captured from one live owner read."""

    persona: str | None
    materialization_capability: object | None


@dataclass(frozen=True, slots=True)
class _Ownership:
    """Current pipeline token and its reconnect metadata."""

    token: object
    persona: str | None
    materialization_capability: _MaterializationCapability | None


#: The committed owner of each session.
_owners: dict[str, _Ownership] = {}
#: Every registered start of each session that has not committed, oldest first.
_attempts: dict[str, dict[object, _Ownership]] = {}
# Guards every read-modify-write of `_owners` and `_attempts` and every mutation
# of a materialization lineage. Re-entrant because `_record` is called while held.
_lock = threading.RLock()


def _record(operation: str, outcome: str) -> None:
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_voice_pipeline_transitions_total",
        1,
        {"transition": operation, "outcome": outcome},
    )
    record_metric("therapy_voice_active_connections", len(_owners.keys() | _attempts))


def claim(
    session_id: str,
    *,
    persona: str | None = None,
    allow_materialization: bool = False,
    materialization_parent: object | None = None,
) -> object:
    """Register the caller and make it the session's owner, in one step."""
    with _lock:
        preempted = session_id in _owners
        ownership = _new_ownership(
            session_id, persona, allow_materialization, materialization_parent
        )
        _owners[session_id] = ownership
        _record("claim", "preemption" if preempted else "success")
        return ownership.token


def register(
    session_id: str,
    *,
    persona: str | None = None,
    allow_materialization: bool = False,
    materialization_parent: object | None = None,
) -> object:
    """Add a pipeline start beside whoever holds the session; it owns nothing yet.

    The returned token is the start's slot in every per-session registry. The
    session counts as live from here (`is_active`), and its owner's finalizer
    stands aside until this start commits or is abandoned (`owns`).
    """
    with _lock:
        ownership = _new_ownership(
            session_id, persona, allow_materialization, materialization_parent
        )
        _attempts.setdefault(session_id, {})[ownership.token] = ownership
        _record("register", "success")
        return ownership.token


def commit(session_id: str, token: object) -> None:
    """Make a registered start the session's owner, displacing the previous one."""
    with _lock:
        attempts = _attempts.get(session_id)
        ownership = None if attempts is None else attempts.pop(token, None)
        if attempts is not None and not attempts:
            del _attempts[session_id]
        if ownership is None:
            _record("commit", "mismatch")
            return
        preempted = session_id in _owners
        _owners[session_id] = ownership
        _record("commit", "preemption" if preempted else "success")


def abandon(session_id: str, token: object) -> bool:
    """Drop a start that never committed, leaving every other entry as it was.

    Returns True when nobody else holds the session: the start is then kept as
    its owner instead, so the session it may have reopened is still finalized
    (C2 §6.3: re-armed when the last attempt fails to commit).
    """
    with _lock:
        attempts = _attempts.get(session_id)
        ownership = None if attempts is None else attempts.pop(token, None)
        if attempts is not None and not attempts:
            del _attempts[session_id]
        if ownership is None:
            _record("abandon", "mismatch")
            return False
        if session_id in _owners or session_id in _attempts:
            _record("abandon", "success")
            return False
        _owners[session_id] = ownership
        _record("commit", "success")
        return True


def _new_ownership(
    session_id: str,
    persona: str | None,
    allow_materialization: bool,
    materialization_parent: object | None,
) -> _Ownership:
    """One entry, with the lineage its authority entitles it to; `_lock` held."""
    state: _MaterializationState | None = None
    if allow_materialization:
        if materialization_parent is None:
            state = _MaterializationState()
        elif _is_consumed_authority(materialization_parent, session_id):
            lineage = cast("_MaterializationCapability", materialization_parent)
            # A lineage that became durable between the caller's last look
            # and this claim needs no authority: the row it would have
            # created already exists. Inheriting the state here would hand
            # out a capability `consume_materialization` must refuse anyway,
            # and raising would kill a connection over a race the caller
            # cannot close — there is no await between its recheck and this
            # call, but the durable write happens on a worker thread.
            state = None if lineage.state.persisted else lineage.state
        else:
            raise ValueError("materialization parent is not consumed authority")
    elif materialization_parent is not None:
        raise ValueError("materialization parent requires materialization authority")
    return _Ownership(
        token=_OwnerToken(state),
        persona=persona,
        materialization_capability=(
            _MaterializationCapability(session_id, state) if state is not None else None
        ),
    )


def _is_consumed_authority(candidate: object, session_id: str) -> bool:
    """Whether this object is authority this session handed out and took back."""
    return (
        isinstance(candidate, _MaterializationCapability)
        and candidate.session_id == session_id
        and candidate.consumed
    )


def standing_aside(session_id: str, token: object) -> bool:
    """Whether this token owns the session while another start of it is in flight.

    A deferral, not a loss (C2 LD20): that start either commits and takes the
    session, or is abandoned and leaves it to this owner, whose finalizer waits
    to find out which rather than giving up.
    """
    with _lock:
        ownership = _owners.get(session_id)
        return (
            ownership is not None
            and ownership.token is token
            and session_id in _attempts
        )


def owns(session_id: str, token: object) -> bool:
    """Whether this token owns the session, with no other start of it in flight.

    A finalizer asks this before it starts, once it is no longer standing aside.
    """
    with _lock:
        ownership = _owners.get(session_id)
        owned = (
            ownership is not None
            and ownership.token is token
            and session_id not in _attempts
        )
        if not owned:
            # A stale finalizer discovering it lost ownership is a signal the
            # ownership-leak alert consumes; never the session ID.
            _record("owns", "mismatch")
        return owned


def release(session_id: str, token: object) -> None:
    """Drop this token's entry — the owner's or a start's — and nothing else."""
    with _lock:
        ownership = _owners.get(session_id)
        attempts = _attempts.get(session_id)
        if ownership is not None and ownership.token is token:
            del _owners[session_id]
        elif attempts is not None and attempts.pop(token, None) is not None:
            if not attempts:
                del _attempts[session_id]
        else:
            _record("release", "mismatch")
            return
        _record("release", "success")


def is_active(session_id: str) -> bool:
    """Whether any pipeline holds this session, committed or still starting."""
    with _lock:
        return session_id in _owners or session_id in _attempts


def any_active() -> bool:
    """Whether any session at all is held, stored or not (C2 §6.5)."""
    with _lock:
        return bool(_owners or _attempts)


def _current(session_id: str) -> _Ownership | None:
    """The owner's entry, else the newest start's; `_lock` held."""
    ownership = _owners.get(session_id)
    if ownership is not None:
        return ownership
    attempts = _attempts.get(session_id)
    return next(reversed(attempts.values())) if attempts else None


def session_persona(session_id: str) -> str | None:
    """Return persona metadata retained by an active ephemeral session."""
    with _lock:
        ownership = _current(session_id)
        return ownership.persona if ownership is not None else None


def snapshot(session_id: str) -> LeaseSnapshot | None:
    """Capture persona and ephemeral authority in one ownership read."""
    with _lock:
        ownership = _current(session_id)
        if ownership is None:
            return None
        return LeaseSnapshot(
            persona=ownership.persona,
            materialization_capability=ownership.materialization_capability,
        )


def mark_persisted(session_id: str, token: object) -> None:
    """Revoke this reconnect lineage once any owner creates its durable row."""
    if not isinstance(token, _OwnerToken):
        return
    state = token.materialization_state
    if state is None:
        return
    with _lock:
        state.persisted = True
        ownership = _owners.get(session_id)
        if ownership is not None:
            revoked = _without_lineage(ownership, state)
            if revoked is not None:
                _owners[session_id] = revoked
        for attempt, entry in tuple(_attempts.get(session_id, {}).items()):
            revoked = _without_lineage(entry, state)
            if revoked is not None:
                _attempts[session_id][attempt] = revoked


def _without_lineage(
    ownership: _Ownership, state: _MaterializationState
) -> _Ownership | None:
    """The entry without its capability, if that capability is of `state`'s lineage."""
    capability = ownership.materialization_capability
    if capability is None or capability.state is not state:
        return None
    return _Ownership(
        token=ownership.token,
        persona=ownership.persona,
        materialization_capability=None,
    )


def materialization_authority(session_id: str) -> object:
    """The authority main's grant stands for here, for a start to present (G3).

    Of the lineage this process already holds for the session, if it holds one;
    otherwise the first of one in this process. `store.has_session` is still what
    stops a resurrection across processes: a row that exists takes no authority.
    """
    with _lock:
        ownership = _current(session_id)
        capability = None if ownership is None else ownership.materialization_capability
        return capability or _MaterializationCapability(
            session_id, _MaterializationState()
        )


def consume_materialization(session_id: str, capability: object | None) -> bool:
    """Consume offer-time authority for one absent ephemeral session.

    Durability, not arity, is what stops a resurrection. An earlier revision
    refused a second consumption outright, which read as "single use" but
    bought nothing here: a lineage that has become durable is already refused
    on `state.persisted`, and a lineage that has not is exactly the reconnect
    this authority exists to serve. What that refusal did buy was a failure —
    two offers for the same ephemeral id, which a flapping client posts by
    construction, handed the loser a dead connection instead of a session.
    So consumption is idempotent while the lineage is still ephemeral, and
    `consumed` remains the record that this capability came back through here
    rather than being fabricated by a caller.
    """
    if not isinstance(capability, _MaterializationCapability):
        return False
    with _lock:
        if capability.session_id != session_id or capability.state.persisted:
            return False
        capability.consumed = True
        return True
