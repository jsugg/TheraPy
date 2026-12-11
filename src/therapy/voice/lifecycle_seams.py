"""Test-only lifecycle seams: fail, hold and release one page's connection attempts.

The C2 lifecycle carriers (spec C2 §8 H6) need to make a connected replacement
fail to start, stop a promotion between its build and its install, and keep a
departure from finishing — on demand, for one page, and for nobody else. A seam
is armed for a page (`client_id`, so it hits every attempt from that page while
armed) or for a session, and the voice gateway's hooks ask this registry about
each attempt they reach.

One holds a conversation's reply instead (S11): `hold_before_canonical_commit`,
armed for a session, parks a reply that is written and not yet stored, just ahead of
its canonical commit, so a carrier can bring the page back on another conversation
while the first still holds its answer.

Two hold a reply's race with a return (AC-7), both armed for a session:
`hold_before_reply_obligation` parks a returning conversation's build once it has read
its history, before it decides whether it owes the resumed turn a reply; and
`hold_after_canonical_commit` parks a reply once it is stored, before it is voiced and
lands.

One seam is about the control stream instead (S8): `drop_frame`, armed for a frame
type, loses every frame of that type crossing a worker's end of the stream while
armed, as a frame lost on the way would be. Its record of what it dropped is what
a release hands back.

The rest are barriers a worker-death carrier kills a worker at (C3): each parks one
operation at one boundary, outside any store transaction, and its `held` record
names the boundary reached, by page or session, turn, the process's incarnation and
its pid, which is what the carrier kills. A connection's: before its answer leaves
(`hold_before_answer`), once main has routed it and it connects
(`hold_before_peer_connected`), and after its commit, before `committed` leaves
(`hold_before_committed`); `barrier` is before that commit. A recording's: before its
durable acceptance (`hold_before_voice_intake`), and after it, before any ACK of it
leaves, a resend's included (`hold_before_intake_ack`). A claimed recording's, on its
way to an answer (Part 5): claimed, before its decode begins (`hold_before_decode`),
and with its words stored, before its reply begins (`hold_after_recognition`). A spoken
reply's publication (Part 7): its words stored and its voice in hand, before the fenced
publication (`hold_before_audio_publication`); its audio row committed, before the
pipeline's next step (`hold_after_audio_publication`); and complete in the store, before
it is shown or its landing reported (`hold_before_landing_report`). One is main's own
(C3 R4 §2): its answer push marked attempted, before the send
(`hold_before_push_send`), armed for a session in main.

Two gates, both read from this process's OWN environment
(`THERAPY_E2E_LIFECYCLE_FAULT=1`, env-only like the stall switch, and so
honoured in production mode): arming is refused without it, and once it is gone
every seam lets go of what it holds and does nothing more. Letting go is never
refused. A conversation worker answers the IPC `test_seam` message from the
same registry (S7), so a worker whose own environment lacks the switch refuses it.

Nothing is held past a deadline. At expiry a seam RELEASES what it holds — a
parked promotion goes on to its install, a held departure finishes — and logs
`test_seam outcome=released_by_timeout`, which voids the carrier relying on it.
The serving process closes the registry at shutdown, so no seam or timer
outlives the loop that armed it.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

from therapy.observability.logging import emit_event
from therapy.voice.recovery_policy import (
    FOREGROUND_REPLY_DEADLINE_S,
    accepted_reply_observation_s,
    delegated_recording_observation_s,
    failed_return_observation_s,
)

LIFECYCLE_FAULT_ENV: Final = "THERAPY_E2E_LIFECYCLE_FAULT"
SEAM_EVENT: Final = "test_seam"
ENABLED_EVENT: Final = "test_seam.enabled"

#: The seams a page's or a session's connection attempts meet.
type HoldName = Literal[
    "barrier",
    "hold_departure_completion",
    "hold_before_canonical_commit",
    "hold_after_canonical_commit",
    "hold_before_reply_obligation",
    "hold_before_answer",
    "hold_before_peer_connected",
    "hold_before_committed",
    "hold_before_voice_intake",
    "hold_before_intake_ack",
    "hold_before_decode",
    "hold_after_recognition",
    "hold_before_audio_publication",
    "hold_after_audio_publication",
    "hold_before_landing_report",
    "hold_before_push_send",
]
type AttemptSeamName = HoldName | Literal["fail_promotion"]
type SeamName = AttemptSeamName | Literal["drop_frame"]

# The original fail-promotion window remains available for arming, hide and disarm.
FAIL_PROMOTION_CONTROL_ROOM_S: Final = 60.0

# B observes listening, empty history and its session greeting; C observes its first connected send.
_THIRD_DEVICE_CONNECTIONS_S: Final = 4 * 60.0
# B promotion, B durable recording ACK, C promotion, and B retirement.
_THIRD_DEVICE_TRANSITIONS_S: Final = 4 * 30.0
# The control-plane first-send log marker uses the carrier's server-event allowance.
_THIRD_DEVICE_FIRST_SEND_S: Final = 90.0
# Browser driver commands use the default 30 s action ceiling.
_THIRD_DEVICE_BROWSER_COMMAND_S: Final = 30.0
# A's hide may take all six driver calls before the DOM fallback finishes.
_THIRD_DEVICE_HIDE_S: Final = 6 * _THIRD_DEVICE_BROWSER_COMMAND_S
# B: turn IDs twice, pointer down and up (two calls each), fixture playback, and begin ACK.
THIRD_DEVICE_CAPTURE_S: Final = 7 * _THIRD_DEVICE_BROWSER_COMMAND_S + 5.0
# B: page, init, navigation, history (two), new, mic probe, observer arm, session and peer reads.
_THIRD_DEVICE_B_SETUP_S: Final = 10 * _THIRD_DEVICE_BROWSER_COMMAND_S
# B: two deny routes and the pre-capture observer heartbeat.
_THIRD_DEVICE_B_CONTROL_S: Final = 2 * _THIRD_DEVICE_BROWSER_COMMAND_S + 5.0
# C: page, instrumentation, navigation, history (two), new visibility, trigger, segment read.
_THIRD_DEVICE_C_CONTROL_S: Final = 8 * _THIRD_DEVICE_BROWSER_COMMAND_S
# Arm/release requests, B status, gate profile, and the memory witness.
_THIRD_DEVICE_WITNESSES_S: Final = 4 * 10.0 + 15.0


def third_device_departure_hold_s() -> float:
    """Observe A through voice delivery, then leave the hold armed through B and C."""
    return (
        accepted_reply_observation_s(voice=True)
        + _THIRD_DEVICE_HIDE_S + _THIRD_DEVICE_B_SETUP_S + THIRD_DEVICE_CAPTURE_S
        + _THIRD_DEVICE_B_CONTROL_S + _THIRD_DEVICE_C_CONTROL_S
        + _THIRD_DEVICE_CONNECTIONS_S + _THIRD_DEVICE_TRANSITIONS_S
        + _THIRD_DEVICE_FIRST_SEND_S + _THIRD_DEVICE_WITNESSES_S
    )


#: The longest each seam stays armed (spec C2 §8 H6); a carrier may ask for less.
SEAM_DEADLINES_S: Final[Mapping[SeamName, float]] = {
    "fail_promotion": failed_return_observation_s() + FAIL_PROMOTION_CONTROL_ROOM_S,
    "barrier": 30.0,
    "hold_departure_completion": third_device_departure_hold_s(),
    # A reply is reached after a real decode and the model's whole answer; a
    # worker-death carrier holds it on from before the kill, through the owner's
    # return, until the recognised words are shown back (its own words wait).
    "hold_before_canonical_commit": 480.0 + (
        # Before-reply recovery can reach this barrier on each side of the worker kill.
        2 * (delegated_recording_observation_s() + FOREGROUND_REPLY_DEADLINE_S)
    ),
    # Past a return's whole build and the reconnect reply's grace beside it, or, for
    # a worker-death carrier, past a real decode and the model's whole answer.
    "hold_after_canonical_commit": 300.0,
    # Inside the build it holds, which main ends at its promotion budget (12 s).
    "hold_before_reply_obligation": 10.0,
    "hold_before_answer": 30.0,
    "hold_before_peer_connected": 30.0,
    "hold_before_committed": 30.0,
    "hold_before_voice_intake": 30.0,
    "hold_before_intake_ack": 30.0,
    # Each holds the first of two recordings while the second is accepted, another
    # conversation connects, and a worker is killed and replaced.
    "hold_before_decode": 300.0,
    "hold_after_recognition": 300.0 + delegated_recording_observation_s(recover=False),
    # Each is reached after a real decode, the model's whole answer and its voice.
    "hold_before_audio_publication": 300.0,
    "hold_after_audio_publication": 300.0,
    "hold_before_landing_report": 300.0,
    # Armed before recording, through publication, mark observation and worker death.
    "hold_before_push_send": 300.0,
    "drop_frame": 60.0,
}
#: How often a held attempt checks that the switch is still on.
_SWITCH_POLL_S: Final = 0.25
_DISABLED: Final = f"{LIFECYCLE_FAULT_ENV} is not set to 1 in this process"


def switched_on() -> bool:
    """Whether this process's own environment carries the lifecycle fault switch."""
    return os.environ.get(LIFECYCLE_FAULT_ENV) == "1"


class SeamDisabled(RuntimeError):
    """This process's environment does not carry the lifecycle fault switch."""


class SeamAlreadyArmed(RuntimeError):
    """The seam is already armed for that key; it must be released first."""


@dataclass(frozen=True, slots=True)
class SeamKey:
    """What a seam hits: every attempt from a page or a session, or a frame type."""

    client_id: str | None = None
    session_id: str | None = None
    frame_type: str | None = None

    def __post_init__(self) -> None:
        if sum(map(bool, (self.client_id, self.session_id, self.frame_type))) != 1:
            raise ValueError("a seam key names exactly one page, session or frame type")


@dataclass(frozen=True, slots=True)
class Attempt:
    """The connection a hook is about: its peer, the page that offered it, its session.

    `turn_ids` are the client turns a held reply answers, for the witness to name.
    """

    pc_id: str
    client_id: str | None
    session_id: str | None
    turn_ids: tuple[str, ...] = ()

    def is_hit_by(self, key: SeamKey) -> bool:
        if key.client_id is not None:
            return self.client_id == key.client_id
        return key.session_id is not None and self.session_id == key.session_id


@dataclass(frozen=True, slots=True)
class ArmedSeam:
    """One armed seam as a caller may see it: its key, time left, whom it holds.

    For `drop_frame`, `held` is every frame it has dropped so far, by type.
    """

    name: SeamName
    key: SeamKey
    remaining_s: float
    held: tuple[str, ...]


@dataclass(eq=False, slots=True)
class _Armed:
    name: SeamName
    key: SeamKey
    expires_at: float
    released: asyncio.Event = field(default_factory=asyncio.Event)
    held: list[str] = field(default_factory=list[str])
    timer: asyncio.TimerHandle | None = None


def _require_switch() -> None:
    if not switched_on():
        raise SeamDisabled(_DISABLED)


def _emit(
    name: SeamName,
    outcome: str,
    attempt: Attempt | None = None,
    *,
    incarnation: str | None = None,
    count: int | None = None,
    artifact: str | None = None,
    severity: int = logging.INFO,
) -> None:
    emit_event(
        SEAM_EVENT,
        severity=severity,
        component="voice",
        operation=name,
        outcome=outcome,
        count=count,
        artifact=artifact,
        incarnation=incarnation,
        pid=os.getpid(),
        pc_id=None if attempt is None else attempt.pc_id,
        session_id=None if attempt is None else attempt.session_id,
        turn_id=None
        if attempt is None or len(attempt.turn_ids) != 1
        else attempt.turn_ids[0],
        turn_ids=None if attempt is None or not attempt.turn_ids else attempt.turn_ids,
    )


class LifecycleSeams:
    """The seams armed in this process, and what the gateway's hooks see of them.

    Loop-owned: arming, releasing and every hook run on the event loop that
    armed the seam, whose timer releases it at its deadline.
    """

    def __init__(self) -> None:
        self._armed: dict[tuple[SeamName, SeamKey], _Armed] = {}
        self._incarnation: str | None = None

    def serve_as(self, incarnation: str) -> None:
        """The worker incarnation this process is: every record names it from now on."""
        self._incarnation = incarnation

    def arm(
        self, name: SeamName, key: SeamKey, deadline_s: float | None = None
    ) -> float:
        """Arm `name` for `key` until released or its deadline; the deadline used."""
        _require_switch()
        if (name == "drop_frame") != (key.frame_type is not None):
            raise ValueError("only drop_frame is keyed by a frame type, and always is")
        ceiling = SEAM_DEADLINES_S[name]
        deadline = ceiling if deadline_s is None else deadline_s
        if not 0 < deadline <= ceiling:
            raise ValueError(f"{name} takes a deadline in (0, {ceiling:g}] seconds")
        if (name, key) in self._armed:
            raise SeamAlreadyArmed(name)
        loop = asyncio.get_running_loop()
        armed = _Armed(name, key, expires_at=loop.time() + deadline)
        armed.timer = loop.call_at(armed.expires_at, self._expire, armed)
        self._armed[(name, key)] = armed
        _emit(name, "armed", incarnation=self._incarnation)
        return deadline

    def release(self, name: SeamName, key: SeamKey) -> tuple[str, ...] | None:
        """Disarm and let go of every attempt held: their peers, None if not armed.

        Never refused for an armed seam. Without the switch every seam is let go,
        and only a request that would let go of nothing is refused.
        """
        armed = self._armed.get((name, key))
        if not switched_on():
            self._let_go_of_all("released_by_disable")
            if armed is None:
                raise SeamDisabled(_DISABLED)
            return tuple(armed.held)
        if armed is None:
            return None
        self._let_go(armed, "released")
        return tuple(armed.held)

    def close(self) -> None:
        """Let go of every seam and cancel its timer: the serving loop is ending."""
        self._let_go_of_all("released_on_close")

    def armed(self) -> list[ArmedSeam]:
        """Every seam armed now, in arming order."""
        now = asyncio.get_running_loop().time() if self._armed else 0.0
        return [
            ArmedSeam(
                name=armed.name,
                key=armed.key,
                remaining_s=max(0.0, armed.expires_at - now),
                held=tuple(armed.held),
            )
            for armed in self._armed.values()
        ]

    def idle(self) -> bool:
        """Nothing armed: the hooks skip building an attempt at all."""
        return not self._armed

    def drops(self, frame_type: str) -> bool:
        """Whether a frame of this type is lost on its way, as a broken stream loses one."""
        if not switched_on():
            self._let_go_of_all("released_by_disable")
            return False
        armed = self._armed.get(("drop_frame", SeamKey(frame_type=frame_type)))
        if armed is None:
            return False
        armed.held.append(frame_type)
        _emit(
            "drop_frame",
            "fired",
            incarnation=self._incarnation,
            count=len(armed.held),
            artifact=frame_type,
        )
        return True

    def fails_promotion(self, attempt: Attempt) -> bool:
        """Whether `attempt` must fail to start, as a replacement that dies would."""
        armed = self._hitting("fail_promotion", attempt)
        if armed is None:
            return False
        _emit("fail_promotion", "fired", attempt, incarnation=self._incarnation)
        return True

    async def hold(self, name: HoldName, attempt: Attempt) -> None:
        """Park `attempt` until its seam is released or reaches its deadline."""
        armed = self._hitting(name, attempt)
        if armed is None:
            return
        armed.held.append(attempt.pc_id)
        _emit(name, "held", attempt, incarnation=self._incarnation)
        try:
            while not armed.released.is_set():
                try:
                    async with asyncio.timeout(_SWITCH_POLL_S):
                        await armed.released.wait()
                except TimeoutError:
                    if not switched_on():
                        self._let_go_of_all("released_by_disable")
        except asyncio.CancelledError:
            _emit(name, "cancelled", attempt, incarnation=self._incarnation)
            raise
        finally:
            armed.held.remove(attempt.pc_id)

    def _hitting(self, name: SeamName, attempt: Attempt) -> _Armed | None:
        # Read again on every hook, so an armed seam is inert once the switch goes.
        if not switched_on():
            self._let_go_of_all("released_by_disable")
            return None
        for armed in self._armed.values():
            if armed.name == name and attempt.is_hit_by(armed.key):
                return armed
        return None

    def _expire(self, armed: _Armed) -> None:
        if self._armed.get((armed.name, armed.key)) is armed:
            self._let_go(armed, "released_by_timeout", severity=logging.WARNING)

    def _let_go_of_all(self, outcome: str) -> None:
        for armed in tuple(self._armed.values()):
            self._let_go(armed, outcome)

    def _let_go(
        self, armed: _Armed, outcome: str, *, severity: int = logging.INFO
    ) -> None:
        """Disarm, cancel the deadline, and wake every attempt the seam holds."""
        del self._armed[(armed.name, armed.key)]
        if armed.timer is not None:
            armed.timer.cancel()
        armed.released.set()
        _emit(
            armed.name,
            outcome,
            incarnation=self._incarnation,
            count=len(armed.held),
            severity=severity,
        )


#: This process's seams: the routes arm them, the gateway's hooks read them.
SEAMS = LifecycleSeams()
