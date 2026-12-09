"""Shared allowances and semantic observations for durable voice recovery."""

from dataclasses import dataclass
from typing import Final, Literal

VOICE_RECOVERY_ATTEMPTS: Final = 3
VOICE_SYNTHESIS_ATTEMPTS: Final = 3
# STT may retry once with a language hint, then the assembler may retry a rejected opening.
DECODE_PASSES_IN_STT: Final = 2
DECODE_PASSES_PER_RECORDING: Final = DECODE_PASSES_IN_STT + 1
# The provider's one foreground generation allowance.
FOREGROUND_REPLY_DEADLINE_S: Final = 90.0
FOREGROUND_REPLY_FIRST_WORD_S: Final = 45.0
FOREGROUND_REPLY_NO_PROGRESS_S: Final = 10.0
# An expired voice attempt must settle or be retried after these bounds.
VOICE_REPLY_OUTER_BOUND_S: Final = 60.0

type RecoveryPhase = Literal["recording", "recognition", "request", "note", "voice", "deferred"]


@dataclass(frozen=True, slots=True)
class ReplyAudioProgress:
    """The canonical reply and original held members addressed by actual audio."""

    assistant_turn_id: int
    held_members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RecoveryProgress:
    """A phase observation under one durable claim, not a lease renewal."""

    turn_id: str
    claim: str
    phase: RecoveryPhase
    sequence: int
    observed_at: float
    deadline: float
    # Earliest observation in a locally verified, uninterrupted chain.
    bridged_since: float | None = None
    reply_audio: ReplyAudioProgress | None = None


def recovery_placement_budget_s(lease_s: float) -> float:
    """Allow placement through one worker warm-up and one unrenewed claim lease."""
    from therapy.inference.client import warm_timeout_s

    return warm_timeout_s() + lease_s


def voice_commit_wait_s(sqlite_write_s: float) -> float:
    """The write lock and the queue allowance for learning its outcome."""
    # The existing write-outcome margin is paid once after the lock wait.
    return sqlite_write_s + 5.0


def recording_observation_s(
    *, decode_s: float, passes: int, attempts: int, outage_s: float,
    handoff_s: float, words_write_s: float,
) -> float:
    """Cover even the decode before an outage, without refunding counted work."""
    # Verified non-dispatch uses the original outage only: no extra decode or restarted horizon.
    return attempts * passes * decode_s + outage_s + (attempts - 1) * handoff_s + words_write_s


def delegated_recording_observation_s(*, recover: bool = True) -> float:
    """An observation guard using the same product bounds as a durable recording."""
    from therapy.inference.client import configured_deadline_s, warm_timeout_s
    from therapy.inference.decode_progress import decode_request_budget_s
    from therapy.memory.store import CONNECT_TIMEOUT_S, VOICE_INTAKE_CLAIM_LEASE_S

    write = voice_commit_wait_s(CONNECT_TIMEOUT_S)
    return recording_observation_s(
        decode_s=decode_request_budget_s(configured_deadline_s()),
        passes=DECODE_PASSES_PER_RECORDING,
        attempts=VOICE_RECOVERY_ATTEMPTS if recover else 1,
        outage_s=warm_timeout_s() if recover else 0.0,
        handoff_s=recovery_placement_budget_s(VOICE_INTAKE_CLAIM_LEASE_S) + write,
        words_write_s=write,
    )


def recognized_reply_observation_s(*, recover: bool = True, voice: bool = False) -> float:
    """Bound observation after the words were filed, through optional voice delivery."""
    from therapy.inference.client import warm_timeout_s
    from therapy.memory.store import CONNECT_TIMEOUT_S

    write = voice_commit_wait_s(CONNECT_TIMEOUT_S)
    # Recognition may resume after a counted claimant dies; reply attempts stay bounded.
    reply = (FOREGROUND_REPLY_DEADLINE_S + write) * (VOICE_RECOVERY_ATTEMPTS if recover else 1)
    synthesis = (
        VOICE_SYNTHESIS_ATTEMPTS * (VOICE_REPLY_OUTER_BOUND_S + write) + warm_timeout_s()
        if voice else 0.0
    )
    return reply + synthesis


def accepted_reply_observation_s(*, recover: bool = True, voice: bool = False) -> float:
    """Bound one answer observed from a durable recording."""
    from therapy.memory.store import VOICE_INTAKE_CLAIM_LEASE_S

    # A replacement may still need placement before its first counted claim.
    placement = recovery_placement_budget_s(VOICE_INTAKE_CLAIM_LEASE_S) if recover else 0.0
    return (
        placement + delegated_recording_observation_s(recover=recover)
        + recognized_reply_observation_s(recover=recover, voice=voice)
    )


def failed_return_observation_s() -> float:
    """Observe a departing owner's decode and commit; replacement is a separate outcome."""
    from therapy.memory.store import CONNECT_TIMEOUT_S

    return (
        delegated_recording_observation_s(recover=False)
        + FOREGROUND_REPLY_DEADLINE_S
        + voice_commit_wait_s(CONNECT_TIMEOUT_S)
    )
