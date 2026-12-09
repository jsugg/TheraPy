"""Keep a retiring pipeline's claims within its departing work."""

from __future__ import annotations

import time
from collections.abc import Collection, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock


def voice_execution_id(assistant_turn_id: int, claim: str) -> str:
    """Identify the execution that holds this reply's voice claim."""
    return f"{assistant_turn_id}:{claim}"


@dataclass(frozen=True, slots=True)
class VoiceGeneration:
    """The exact reply, claim, attempt and membership selected by SQLite."""

    assistant_turn_id: int
    claim: str
    attempts: int
    turns: tuple[str, ...]

    @property
    def execution_id(self) -> str:
        """Return the identity that will cross the relay."""
        return voice_execution_id(self.assistant_turn_id, self.claim)


@dataclass(frozen=True, slots=True)
class _ReservedVoice:
    generation: VoiceGeneration
    lease_until: float


@dataclass(frozen=True, slots=True)
class _CommittedVoice:
    reservation: _ReservedVoice


class DepartureWork:
    """The live scheduler's claim authority, narrowed once its peer departs."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._allowed: frozenset[str] | None = None
        self._attempt: DepartureClaim | None = None
        self._frozen_attempt: DepartureClaim | None = None
        self._pending_voices: dict[str, tuple[str, ...]] = {}
        self._voices: dict[str, None] = {}
        self._frozen_voices: tuple[str, ...] = ()
        self._frozen_pending: frozenset[str] = frozenset()

    def freeze(self, owed: Collection[str], named: Collection[str]) -> None:
        """Snapshot owned and already reserved work; later add only named turns."""
        with self._lock:
            allowed = self._allowed
            if allowed is None:
                reserved = () if self._attempt is None else self._attempt.reserved
                allowed = frozenset(owed).union(reserved)
                if self._attempt is not None and self._attempt.voice is not None:
                    self._frozen_attempt = self._attempt
                self._frozen_voices = tuple(self._voices)
                self._frozen_pending = frozenset(
                    execution for execution, turns in self._pending_voices.items() if allowed.issuperset(turns)
                )
            self._allowed = allowed.union(named)

    def resume(self) -> None:
        """Reopen claim authority if the same pipeline becomes live again."""
        with self._lock:
            self._allowed = None
            self._frozen_attempt = None
            self._frozen_voices = ()
            self._frozen_pending = frozenset()

    def voice_owned(self, execution: str, turns: tuple[str, ...]) -> None:
        """Track a claimed generation that has not reached the relay yet."""
        with self._lock:
            if execution not in self._voices:
                self._pending_voices[execution] = turns

    def voice_handed_on(self, execution: str, *, healthy_predecessors: Collection[str] = ()) -> None:
        """Append a frozen pending generation only behind a proven frozen predecessor."""
        with self._lock:
            self._voices[execution] = None
            self._pending_voices.pop(execution, None)
            if execution in self._frozen_pending:
                self._frozen_pending -= {execution}
                if any(voice in healthy_predecessors for voice in self._frozen_voices):
                    self._frozen_voices += (execution,)

    def voice_ended(self, execution: str) -> None:
        """A finished or fenced execution is no longer ahead of anyone."""
        with self._lock:
            self._voices.pop(execution, None)
            self._pending_voices.pop(execution, None)
            self._frozen_pending -= {execution}
            if execution in self._frozen_voices:
                self._frozen_voices = tuple(voice for voice in self._frozen_voices if voice != execution)

    def frozen_voice_order(self) -> tuple[str, ...]:
        """Read the still-present subset of the original departure queue."""
        with self._lock:
            return self._frozen_voices

    def allowed(self) -> frozenset[str] | None:
        """Return the immutable claim scope, or None while unrestricted."""
        with self._lock:
            return self._allowed

    def allows(self, turn_id: str | None) -> bool:
        """Whether a new local turn belongs to this pipeline's departure."""
        allowed = self.allowed()
        return allowed is None or turn_id is not None and turn_id in allowed

    def holds_reservation(self, now: float, *, settle_s: float) -> bool:
        """Wait only a store-outcome allowance for a selected claim."""
        with self._lock:
            attempt = self._attempt
            return (
                attempt is not None and attempt.reserved_at is not None
                and now < attempt.reserved_at + settle_s
            )

    def reserve(
        self, attempt: DepartureClaim, turns: Collection[str], *, voice: _ReservedVoice | None = None,
    ) -> bool:
        """Choose whether the selected IDs may spend attempts."""
        ids = frozenset(turns)
        with self._lock:
            if self._attempt is not attempt:
                return False
            if voice is not None and attempt.voice is not None:
                return False
            allowed = self._allowed
            if allowed is not None and not ids <= allowed:
                return False
            attempt.reserved |= ids
            if attempt.reserved_at is None:
                attempt.reserved_at = time.monotonic()
            if voice is not None:
                attempt.voice = voice
            return True

    def commit_voice(self, attempt: DepartureClaim, expected: VoiceGeneration) -> bool:
        """Promote only this attempt's exact reservation after SQLite commits."""
        with self._lock:
            voice = attempt.voice
            if self._attempt is not attempt or not isinstance(voice, _ReservedVoice) or voice.generation != expected:
                return False
            attempt.voice = _CommittedVoice(voice)
            return True

    def register_voice(
        self, attempt: DepartureClaim, expected: VoiceGeneration, *, now: float, wall_now: float, settle_s: float,
    ) -> bool:
        """Consume a successful, timely reservation into the normal pending queue."""
        with self._lock:
            voice = attempt.voice
            if (
                self._attempt is not attempt or not isinstance(voice, _CommittedVoice)
                or voice.reservation.generation != expected or attempt.reserved_at is None
                or now >= attempt.reserved_at + settle_s or wall_now >= voice.reservation.lease_until
            ):
                return False
            execution = expected.execution_id
            self._pending_voices[execution] = expected.turns
            if self._frozen_attempt is attempt:
                self._frozen_pending |= {execution}
                self._frozen_attempt = None
            attempt.voice = None
            return True

    @contextmanager
    def claiming(self) -> Generator[DepartureClaim]:
        """Make this claim's authority available inside its store transaction."""
        attempt = DepartureClaim(self)
        with self._lock:
            if self._attempt is not None:
                raise RuntimeError("departure claim selection already in flight")
            self._attempt = attempt
        context = _current.set(attempt)
        try:
            yield attempt
        finally:
            _current.reset(context)
            with self._lock:
                self._attempt = None
                if self._frozen_attempt is attempt:
                    self._frozen_attempt = None


@dataclass(slots=True)
class DepartureClaim:
    """Reserve selected IDs just before their transaction can spend attempts."""

    work: DepartureWork
    reserved: frozenset[str] = frozenset()
    reserved_at: float | None = None
    voice: _ReservedVoice | _CommittedVoice | None = None

    def reserve(self, turns: Collection[str]) -> bool:
        """Reject unowned selection if departure raced the SQLite read."""
        return self.work.reserve(self, turns)

    def reserve_voice(self, generation: VoiceGeneration, *, lease_until: float) -> bool:
        """Reserve the candidate's exact execution, not just permission for its IDs."""
        return self.work.reserve(self, generation.turns, voice=_ReservedVoice(generation, lease_until))

    def commit_voice(self, generation: VoiceGeneration) -> None:
        """Confirm the write; an already-abandoned scheduler cannot gain work."""
        self.work.commit_voice(self, generation)


_current: ContextVar[DepartureClaim | None] = ContextVar("departure_claim", default=None)


def current_departure_claim() -> DepartureClaim | None:
    """Read the scheduler's scoped selection, if this is a pipeline claim."""
    return _current.get()
